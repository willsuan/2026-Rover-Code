"""Paired stereo review with independent reference binding and gaps."""

from importlib.util import find_spec

import numpy as np
import pytest

import make_stereo_fixture as plane
import make_visual_fixture as fixture
import trails_review as T
import window_review as W
from rover_replay.records import canonical, digest, parse

requires_native = pytest.mark.skipif(
    any(find_spec(k) is None for k in ("_stereo_window", "_stereo_patch")),
    reason="requires the two stereo extensions",
)


@pytest.fixture(scope="module")
def files():
    return fixture.specimen(357, "clean", "none", blocks=6)


def write_review(folder, doc):
    path = folder / "comparison.json"
    T.drive.save(path, doc, False)
    return path


def test_disagreement_is_between_increments():
    a, b = np.eye(4), np.eye(4)
    a[1, 3] = 2
    b[:2, :2] = [[0, -1], [1, 0]]
    b[1, 3] = 2.25
    x, y = (dict(accepted=True, optical=dict(rolling=m.tolist())) for m in (a, b))
    d = T.difference(x, y)
    assert d["translation_m"] == pytest.approx(0.25)
    assert d["rotation_rad"] == pytest.approx(np.pi / 2)
    assert T.difference(x, dict(accepted=False)) is None


def test_count_only_and_neither_and_shared_runs():
    blocks = []
    for i, (a, b) in enumerate([(1, 1), (1, 0), (0, 1), (0, 0), (1, 1), (1, 1)], 1):
        blocks.append(
            dict(
                index=i,
                reference={"accepted": bool(a)},
                reduced={"accepted": bool(b)},
                difference=dict(translation_m=0.1 * i, rotation_rad=0.0)
                if a * b
                else None,
            )
        )
    d = T.agreement(blocks)
    assert d["reference_only"] == [2] and d["reduced_only"] == [3]
    assert d["both"] == 3 and d["neither"] == 1
    assert d["connected"] == [dict(first=0, last=1), dict(first=4, last=6)]
    assert T.agreement(blocks[1:4])["translation_m"] is None
    assert T.spans(blocks, ["reference"]) == [
        dict(first=0, last=2),
        dict(first=4, last=6),
    ]


@requires_native
def test_known_camera_and_unchanged_reference(tmp_path, files):
    fixture.write(tmp_path, files)
    held = tmp_path / "isolated.json"
    (tmp_path / "reference.json").rename(held)
    doc = T.review(tmp_path)
    assert not doc["approval"] and doc["detector"]["ratio"] == 0.625
    assert "_stereo_patch" in doc["backend"]
    reference = W.review(tmp_path, accelerated=True)
    for a, b in zip(doc["blocks"], reference["blocks"], strict=True):
        for k in ("support", "tracks", "body", "window", "optical", "reason"):
            assert a["reference"][k] == b[k]
    output = write_review(tmp_path, doc)
    score = T.score(tmp_path, output, held)
    assert score["shared_intervals"] == doc["agreement"]["both"] == 6
    for name in T.NAMES:
        assert score["methods"][name]["end_m"] < 0.06
        assert (
            score["methods"][name]["end_m"] == score["shared"][name]["at_last_shared_m"]
        )
    output.write_bytes(output.read_bytes() + b"\n")
    held.unlink()
    with pytest.raises(ValueError, match="changed stereo comparison"):
        T.score(tmp_path, output, held)


@requires_native
@pytest.mark.parametrize("slot", [0, 3, 6])
def test_broken_prefix_and_survey_clock(tmp_path, files, slot):
    data = dict(files)
    body = parse(data["body.json"])
    spec = parse(data["frames/run.json"])
    body["pairs"][slot] = None
    spec["observations"].pop(slot)
    data["frames/run.json"] = canonical(spec)
    body["camera_sha256"] = digest(data["frames/run.json"])
    data["body.json"] = canonical(body)
    fixture.write(tmp_path, data)
    doc = T.review(tmp_path)
    output = write_review(tmp_path, doc)
    ref = tmp_path / "reference.json"
    score = T.score(tmp_path, output, ref)
    assert score["shared_intervals"] == max(0, slot - 1)
    assert (score["shared"] is None) == (slot == 0)
    for name in T.NAMES:
        assert score["methods"][name]["end_m"] is None
        if slot < 6:
            assert doc["blocks"][slot][name]["reason"] == "restart"
            assert doc["blocks"][slot + 1][name]["window"]["poses"] == 2
    truth = parse(ref.read_bytes())
    truth["readings"][-1]["taken_ms"] += 1
    ref.write_bytes(canonical(truth))
    with pytest.raises(ValueError, match="clock"):
        T.score(tmp_path, output, ref)


@requires_native
def test_rectified_uses_no_body_pose_and_retains_refusals(tmp_path):
    folder = tmp_path / "frames"
    plane.generate(folder)
    d = T.review(folder, rectified=True)
    assert d["mode"] == "rectified" and "body_from_optical" not in d
    for k in T.NAMES:
        assert all(r[k]["body"] is None for r in d["blocks"])
        reasons = [r[k]["reason"] for r in d["blocks"]]
        assert reasons[1:5] == ["skew", "stereo_identity", "expired", "restart"]
        assert reasons[7:] == ["clock_reset", "clock_reset"]
