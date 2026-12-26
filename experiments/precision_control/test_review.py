"""Check the offline payload, separate camera clocks and measurement precision."""

from __future__ import annotations

import numpy as np
import pytest
from rover_replay.records import parse

from . import review


def test_track_overlay_preserves_launch_and_camera_timestamps():
    times = np.arange(83)
    estimate = np.stack([times * 0.001, np.zeros_like(times), times * 0.0003], 1)
    x = dict(
        poses=np.repeat(estimate, 5, axis=0)[:411],
        estimate=estimate,
        received=times % 2 == 0,
        supported=times[1:] % 2 == 0,
    )
    outcomes = dict(
        declined=False,
        success=False,
        strike=True,
        reason="contact",
        hold_ms=100,
        first_ms=82,
        observed_ms=100,
        peak_n=1.001,
        geometry="test",
        end_m=0.2,
        end_yaw_rad=0.07,
        end_speed_mps=0.01,
        end_turn_radps=0.01,
        unsettled=False,
        calls=1,
        delivered=42,
        supported=41,
    )
    t = review.track("precision", x, outcomes)
    assert t["actual"] == t["estimate"] and len(t["actual"]) == 83
    assert t["received"] == "10" * 41 + "1"
    assert t["support"] == "00" + "10" * 40 + "1"
    assert t["outcome"]["first_ms"] == 82
    with pytest.raises(ValueError):
        review.track("precision", x, dict(outcomes, declined=True))


def test_template_is_self_contained_and_data_is_not_markup():
    data = dict(source="</script>", scope="synthetic", pilot=True, cases=[])
    html = review.page(data)
    assert b"__MEASUREMENTS__" not in html
    assert b"<script src" not in html and b"http:" not in html and b"https:" not in html
    _, section = html.split(b'<script type="application/json" id="data">')
    raw = section.split(b"</script>")[0]
    assert b"<" not in raw and parse(raw) == data


def test_velocity_is_shown_only_at_the_decision_using_it():
    x = dict(
        motion=np.zeros((82, 3)),
        prior=np.zeros((82, 3)),
        age=np.full(36, -1),
        delta=np.zeros((35, 2)),
    )
    x["motion"][1, 0] = 0.35
    x["prior"][1, 0] = 0.30
    x["age"][1] = 0
    values = dict(calls=2, status="A" + "H" * 34)
    rows = review.feedback("weighted", x, values)
    assert rows[0] == dict(
        ms=200, after=0.35, before=0.30, code="A", age_ms=0, correction=[0.0, 0.0]
    )
    assert rows[1] == dict(ms=400, code="H")
    assert rows[-1] == dict(ms=7000, code="H")


@pytest.mark.parametrize("velocity", [False, True])
def test_released_examples_are_selected_from_the_scored_runs(velocity):
    from . import ledger
    from .velocity import ledger as second
    from rover_replay.records import digest

    module = second if velocity else ledger
    file = module.HERE / "review.html"
    if velocity and not file.exists():
        pytest.skip("examples not released")
    page = file.read_bytes()
    doc = parse(
        page.split(b'<script type="application/json" id="data">')[1].split(
            b"</script>"
        )[0]
    )
    report = (module.HERE / ledger.JSON).read_bytes()
    scores = parse(report)
    rows = module.read((module.HERE / ledger.CSV).read_bytes())
    assert not doc["pilot"] and doc["source"] == digest(report)
    assert doc["overview"] == review.overview(scores, velocity)
    assert page == review.page(doc)
    if velocity:
        requested = [(z["part"], z["index"], z["roles"]) for z in scores["examples"]]
    else:
        requested = [
            (p, x["index"], x["roles"])
            for p in ("combined", "glare", "blind")
            for x in scores["examples"][p]
        ]
    shown = []
    for scene in doc["cases"]:
        part, i = scene["part"], scene["index"]
        shown.append((part, i, scene["roles"]))
        assert scene["source"] == scores["origin"]["manifests"][part]
        for run in scene["runs"]:
            key = run["id"]
            z = rows[part][i][key]
            actual = np.asarray(run["actual"])
            assert actual.shape == np.shape(run["estimate"]) == (83, 3)
            assert run["received"].count("1") == z["delivered"]
            assert run["support"].count("1") == z["supported"]
            assert run["outcome"]["success"] == z["success"]
            assert run["outcome"]["first_ms"] == z["first_ms"]
            end = np.linalg.norm(actual[-1, :2] - np.asarray(scene["plan"])[-1, :2])
            assert end == pytest.approx(z["end_m"], abs=2e-6)
            if velocity and key == "weighted":
                assert "".join(r["code"] for r in run["feedback"]) == z["status"]
    assert sorted(shown) == sorted(requested)
