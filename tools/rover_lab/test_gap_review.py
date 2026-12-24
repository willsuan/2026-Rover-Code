"""Check the passive reader on exact fixture bytes and broken measurement clocks."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from rover_replay.records import canonical, digest, parse
from visual_motion.reacquire import bundle

import gap_review as gap
import make_visual_fixture as fixture
import visual_review


@pytest.fixture(scope="module")
def original():
    cv2.setNumThreads(1)
    return fixture.specimen(357, "clean", "none", blocks=24)


def encode(x):
    return canonical(x) + b"\n"


def modify(record, loss, edit=None):
    target = dict(record)
    body = parse(target["body.json"])
    manifest = parse(target["frames/run.json"])
    for idx in sorted(loss, reverse=True):
        body["pairs"][idx] = None
        manifest["observations"].pop(idx)
    if edit:
        edit(body, manifest)
    target["frames/run.json"] = encode(manifest)
    body["camera_sha256"] = digest(target["frames/run.json"])
    target["body.json"] = encode(body)
    return target


def test_no_dependency_on_reference_when_generating(tmp_path, original):
    inputs = modify(original, range(10, 18))
    ref = inputs.pop("reference.json")
    fixture.write(tmp_path, inputs)
    result = gap.review(tmp_path)
    assert result["lost"] == list(range(10, 18)) and result["missing"] >= 9
    (event,) = result["events"]
    assert event["anchor"] == 9 and event["returned"] == 18
    assert event["before"]["sample"] != event["after"]["sample"]
    assert event["after"]["ready_ns"] > event["after"]["left_ns"]
    unchanged = visual_review.review(tmp_path)
    for i, (a, b) in enumerate(
        zip(result["blocks"], unchanged["blocks"], strict=True), 1
    ):
        method = a["observer"]
        assert method["prior"]["pose"] == b["observer"][unchanged["method"]]["pose"]
        assert a["velocity_mps"] == list(b["observer"][unchanged["method"]]["velocity"])
        if i < 18:
            assert method["prior"] == method["selected"] == method["wide"]
    locked = encode(result)
    missing = tmp_path / "missing.json"
    with pytest.raises(ValueError, match="changed gap"):
        gap.score(tmp_path, locked + b" ", missing)
    target = tmp_path / "reference.json"
    target.write_bytes(ref)
    score = gap.score(tmp_path, locked, target)
    hit = score["events"][0]["position_error_m"]
    assert hit["selected"] < 0.02 and hit["prior"] > 0.08
    reference = parse(ref)
    reference["source"] = result["imu"]
    target.write_bytes(encode(reference))
    with pytest.raises(ValueError, match="unmatched pose"):
        gap.score(tmp_path, locked, target)


@pytest.mark.parametrize(
    "loss,events",
    [
        ([], []),
        ([0, 1, 2, 3], []),
        ([1, 2], [(0, 3)]),
        ([1, 6, 7, 21, 24], [(0, 2), (5, 8), (20, 22)]),
        (list(range(1, 15)), [(0, 15)]),
        (list(range(25)), []),
    ],
)
def test_bracket_only_real_gaps(tmp_path, original, loss, events):
    fixture.write(tmp_path, modify(original, loss))
    result = gap.review(tmp_path)
    assert [(z["anchor"], z["returned"]) for z in result["events"]] == events
    if events == [(0, 15)]:
        assert result["events"][0]["selected"]["reason"] == "out_of_range"
    for row in result["blocks"]:
        a = row["observer"]
        assert a["prior"]["pose"]["yaw"] == a["wide"]["pose"]["yaw"]
    if not events:
        assert all(
            b["observer"]["prior"] == b["observer"]["wide"] for b in result["blocks"]
        )


@pytest.mark.parametrize("issue", ["profile", "clock"])
def test_reject_wrong_calibration_or_late_exposure(tmp_path, original, issue):
    def change(body, manifest):
        if issue == "clock":
            manifest["observations"][0]["ready_ns"] += 101_000_000
        else:
            body["body_from_optical"][2][-1] += 0.02

    fixture.write(tmp_path, modify(original, [3], change))
    with pytest.raises(ValueError):
        gap.review(tmp_path)


def test_profile_is_read_only():
    reader = bundle.load()
    assert reader.key == bundle.SELECTION
    assert all(not v.flags.writeable for v in reader.weights.values())
    with pytest.raises(TypeError):
        reader.weights["constant"] = np.zeros(1)
    with pytest.raises(ValueError, match="different recovery"):
        bundle.decode(bundle.PATH.read_bytes() + b" ")


def test_veto_preserves_each_accumulated_offset(tmp_path, original, monkeypatch):
    # Mix an accepted large displacement, a veto, and an unavailable query.
    fixture.write(tmp_path, modify(original, [3, 4, 8, *range(10, 23)]))
    large = np.array([0.39, -0.18])
    calls = []

    def confirm(exposure, proposal):
        calls.append(exposure)
        return gap.wide.Check(large, "")

    def choose(exposure, checked):
        assert exposure is calls[-1]
        return checked if len(calls) == 1 else gap.wide.Check(None, "local_support")

    monkeypatch.setattr(gap.wide, "confirm", confirm)
    monkeypatch.setattr(gap.compete, "decide", choose)
    record = gap.review(tmp_path)
    assert record["format"] == "gap-review-2"
    events = record["events"]
    assert [e["retained"]["reason"] for e in events] == [
        "",
        "local_support",
        "unavailable",
    ]
    assert events[1]["retained"]["correction_m"] == list(
        events[1]["selected"]["correction"]
    )
    assert len(calls) == 2
    positions = np.zeros((2, 2))
    blocks = record["blocks"]
    for item in blocks:
        if item["event"] is not None:
            event = events[item["event"]]
            anchor = blocks[event["anchor"] - 1]["observer"]["prior"]["pose"]
            c, s = np.cos(anchor["yaw"]), np.sin(anchor["yaw"])
            for offset, name in zip(positions, ("wide", "retained"), strict=True):
                offset += np.array([[c, -s], [s, c]]) @ event[name]["correction_m"]
        obs = item["observer"]
        prior = obs["prior"]["pose"]
        for offset, name in zip(positions, ("wide", "retained"), strict=True):
            p = obs[name]["pose"]
            np.testing.assert_allclose(
                [p["x"] - prior["x"], p["y"] - prior["y"]], offset, atol=1e-14, rtol=0
            )
            assert p["yaw"] == prior["yaw"]
    assert np.linalg.norm(positions[0] - positions[1]) > 0.2


def test_previous_format_can_be_verified_without_veto(tmp_path, original, monkeypatch):
    fixture.write(tmp_path, modify(original, [3, 4]))
    monkeypatch.setattr(
        gap.compete, "decide", lambda *_: pytest.fail("unexpected veto")
    )
    older = gap.review(tmp_path, legacy=True)
    assert older["format"] == "gap-review-1" and "retained" not in older["events"][0]
    result = gap.score(
        tmp_path, encode(older), tmp_path / "reference.json", legacy=True
    )
    assert result["format"] == "gap-score-1"
    assert set(result["methods"]) == {"prior", "wide", "selected"}
