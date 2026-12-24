"""Cross-check the optional passive diagnosis against independent processing paths."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import low_progress as L
import make_visual_fixture as fixtures
import floor_motion
from rover_replay.records import canonical, parse
from progress_response import replay, profile


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("motion")
    fixtures.write(root, fixtures.specimen(357, "clean", "none"))
    rec = L.V.open_recording(root)
    raw, _ = L.acquire(rec, False)
    return root, raw, profile.load(), L.review(root)


def test_light_reader_is_frozen():
    code = (
        "import low_progress as x,sys; q=x.profile.load(); "
        "assert set(q.models)==set(x.replay.F.TYPES); "
        "assert not {'torch','mujoco','rclpy'}.intersection(sys.modules)"
    )
    subprocess.run([sys.executable, "-B", "-c", code], check=True)
    with pytest.raises(ValueError):
        profile.decode(profile.PATH.read_bytes() + b"x")


def test_compare_to_previous_readers(study):
    root, _, _, doc = study
    assert not doc["approval"] and doc["observer_layout"] == "none"
    prior = L.forecast.review(root)
    floor = floor_motion.review(root)
    for a, b in zip(doc["blocks"], floor["blocks"], strict=True):
        assert a["taken_ms"] == b["taken_ms"]
        for k, old in (("previous", "dual"), ("floor", "ground"), ("local", "local")):
            np.testing.assert_allclose(
                a["observer"][k]["velocity"], b["observer"][old]["velocity"], atol=2e-6
            )
    assert len(doc["windows"]) == 11
    for x, y in zip(doc["windows"], prior["windows"]):
        assert x["completed"] == y["completed"] and x["taken_ms"] == y["taken_ms"]
        for k in ("identified", "recurrent"):
            np.testing.assert_allclose(x["as_issued"][k], y["as_issued"][k], atol=5e-6)


def test_replay_only_receives_earlier_sensors(study):
    _, raw, readers, doc = study
    altered = {k: v.copy() for k, v in raw.items()}
    for k in ("ground", "images", "quality"):
        altered[k][:, 20:] = 0
    altered["raw"][:, 20:, 2] = 0
    blocks, windows = replay.evaluate(altered, readers)
    assert windows[0] == {k: v for k, v in doc["windows"][0].items() if k != "taken_ms"}
    assert windows[-1]["as_issued"] != doc["windows"][-1]["as_issued"]
    for i, x in enumerate(blocks):
        if i < 20:
            assert x["observer"] == doc["blocks"][i]["observer"]
        else:
            assert x["fallback"]
            assert (
                x["observer"]["targeted"]["velocity"]
                == x["observer"]["local"]["velocity"]
            )
    with pytest.raises(ValueError):
        replay.evaluate(dict(raw, truth=np.zeros(1)), readers)


def test_all_offered_command_prefixes(study):
    _, raw, readers, doc = study
    altered = {k: v.copy() for k, v in raw.items()}
    altered["raw"][:, 27:, :2] = [-0.45, -0.22]
    rows, windows = replay.evaluate(altered, readers)
    assert rows[26]["observer"] == doc["blocks"][26]["observer"]
    for k in replay.FORECASTS:
        x, y = [w["as_issued"][k] for w in (windows[0], doc["windows"][0])]
        np.testing.assert_allclose(x[:7], y[:7], rtol=0, atol=1e-7)
        assert x != y
    for k in replay.F.TYPES:
        assert all(0 <= z <= 1 for z in windows[0]["predicted_fraction"][k])


@pytest.mark.parametrize("issue", ["changed", "infinite", "short", "range"])
def test_require_held_requests(issue):
    x = np.zeros((200, 2))
    if issue == "changed":
        x[11, 0] = 0.5
    if issue == "infinite":
        x[0, 0] = np.inf
    if issue == "range":
        x[:5, 1] = 1.3
    if issue == "short":
        x = x[:-5]
    rec = SimpleNamespace(
        requests=lambda: x, body={"pairs": [None] * (1 + len(x) // 5)}
    )
    with pytest.raises(ValueError):
        L.issued(rec)


def test_score_requires_unchanged_prediction_and_independent_reference(study, tmp_path):
    root, _, _, doc = study
    path = tmp_path / "prediction.json"
    ref = root / "reference.json"
    path.write_bytes(canonical(doc) + b"\n")
    x = L.score(root, path, ref)
    assert not x["approval"] and x["overlapping_windows"] == 11
    assert x["methods"]["targeted"]["end_m"] < 0.01
    assert x["forecasts"]["persistence"]["20"]["mean_m"] < 0.14
    assert x["forecasts"]["recurrent"]["20"]["mean_m"] > 0.95
    v = parse(ref.read_bytes())
    v["source"] = doc["camera"]
    same = tmp_path / "nonindependent.json"
    same.write_bytes(canonical(v))
    with pytest.raises(ValueError, match="pose reference"):
        L.score(root, path, same)
    path.write_bytes(canonical(dict(doc, missing=1000)) + b"\n")
    with pytest.raises(ValueError, match="different prediction"):
        L.score(root, path, tmp_path / "absent.json")


def test_recorded_or_gap_inputs_receive_no_synthetic_radius(study):
    _, _, readers, d = study
    assert d["diagnostic_radii"]["scope"] == "synthetic-comparison"
    assert L.radii("recorded", True, d["blocks"], d["windows"], readers) is None
    assert L.radii("synthetic", False, d["blocks"], d["windows"], readers) is None
    assert L.radii("synthetic", True, d["blocks"][:40], d["windows"], readers) is None


def test_all_views_missing_even_with_wheels(tmp_path):
    fixtures.write(tmp_path, fixtures.specimen(357, "blind", "six", blocks=40))
    doc = L.review(tmp_path)
    assert doc["diagnostic_radii"] is None
    assert doc["recorded_layout"] == "six" and doc["observer_layout"] == "none"
    assert doc["missing"] == 40 and doc["windows"][0]["neither"] == 20
    for row in doc["blocks"]:
        assert row["observer"]["local"] == row["observer"]["targeted"]
        assert row["weights"] == [[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]
