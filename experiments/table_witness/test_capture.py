"""Recording bindings and inclusive mechanical outcome accounting."""

from copy import deepcopy

import numpy as np
import pytest

from rover_replay.records import canonical
from . import capture, calibrate, fixture as F, trial as T, score


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    folder = tmp_path_factory.mktemp("pair")
    capture.write_fixture(folder, calibrate.PILOT, "common")
    spec, key = capture.load_metadata(folder / "capture.json")
    marks, _ = capture.load_metadata(folder / "markers.json")
    return folder, spec, key, marks


def test_read_only_recording_accepts_consistent_binding_and_no_approval(example):
    folder, spec, key, marks = example
    before = {f.name: f.read_bytes() for f in folder.iterdir()}
    result = capture.review(folder)
    assert result["decision"] == "review"
    assert result["approval"] is False
    assert result["source"] == "synthetic"
    assert result["capture_sha256"] == key
    assert len(result["cameras"]) == 2
    assert all(v["reason"] == "consistent" for v in result["depth_planes"])
    assert before == {f.name: f.read_bytes() for f in folder.iterdir()}
    with pytest.raises(ValueError):
        F.replace_spec(dict(spec, source="recorded"), spec["cameras"])
    with pytest.raises(ValueError):
        capture.read_image(folder / "eye1.gray", marks["frames"][0]["sha256"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("epoch", True),
        ("source", "recorded"),
        ("run_id", "changed"),
        ("plate_id", "synthetic-base"),
        ("layout_sha256", "other"),
        ("capture_sha256", "different"),
        ("unknown", 1),
    ],
)
def test_cross_capture_substitution_fails(example, field, value):
    _, spec, key, marks = example
    with pytest.raises(ValueError):
        capture.linked(spec, key, {**marks, field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("error_ms", 3),
        ("error_ms", True),
        ("sensor_id", "fixture-0"),
        ("calibration_id", "other"),
        ("settled", False),
        ("image_ms", 5000),
        ("image_ms", 109),
        ("image_ms", 0),
    ],
)
def test_auxiliary_timing_and_calibration_binding(example, field, value):
    _, spec, key, marks = example
    changed = deepcopy(marks)
    changed["frames"][1][field] = value
    with pytest.raises(ValueError):
        capture.linked(spec, key, changed)
    with pytest.raises(ValueError):
        capture.linked(dict(spec, now_ms=15000), key, marks)


def test_hold_is_counted_before_any_grip_observation():
    held = T.outcome(T.held(T.Configuration(None, "missing_witness")), None)
    T.validate_outcome(held, False)
    assert held["frames"] == 0 and held["registration_hold"]
    assert not any(held[k] for k in ("proposed", "verified", "within_5", "lost"))
    totals = score.totals([dict(outcomes={"common_aligned": held})], "common_aligned")
    assert totals["holds"] == totals["registration_hold"] == 1
    assert totals["auxiliary_per_start"] == 2
    with pytest.raises(ValueError):
        T.validate_outcome(dict(held, verified=True), False)


def test_table_and_other_part_contact_remain_incidents():
    event = dict(
        registration_hold=False,
        proposed=True,
        selected=True,
        outcome="observed",
        frames=5,
        wrong_tool=False,
        transfer="trial",
        mechanical=True,
        evidence="witness",
        physical="held",
        witness="canceling",
        site="site",
        landing_xy=[0.0, 0.0],
        proposal={},
        unintended_contact=True,
        lost=False,
        verified=False,
        reason="pad_hit_table",
        visible=True,
        within_5=False,
        within_10=False,
        mechanical_refusal=False,
        other_failure=False,
    )
    T.validate_outcome(event, False)
    T.validate_outcome(dict(event, reason="pad_hit_other_part"), False)
    with pytest.raises(ValueError):
        T.validate_outcome(dict(event, unintended_contact=False), False)


def test_registration_uses_only_early_ranges_and_veto_cannot_move_the_grip(example):
    folder, spec, _, _ = example
    _, depth = capture.pair.read_arrays(
        folder / "frames.npz", spec["sha256"], extended=True
    )
    cameras, images = T.alternate_inputs(F.surveyed(), calibrate.PILOT)
    plans, audits = T.configurations(
        cameras, images, depth[:, :5], calibrate.Limits(0.8, 3.0, "pilot")
    )
    assert plans["common_check_only"].cameras is None
    assert plans["common_aligned"].cameras is not None
    assert plans["common_plane"] == plans["common_aligned"]
    assert plans["moved_checked"].cameras is None
    assert plans["moved_unchecked"].cameras is not None
    assert plans["tilt_plane"].cameras is None
    assert plans["nominal_plane"] == plans["nominal"]
    assert audits["one_depth"]["planes"][1]["reason"] == "insufficient_support"
    assert canonical(
        T.configurations(
            cameras, images, depth[:, :5], calibrate.Limits(0.8, 3.0, "pilot")
        )[1]
    ) == canonical(audits)
    with pytest.raises(ValueError):
        T.configurations(
            cameras, images, np.zeros_like(depth), calibrate.Limits(0.8, 3.0, "pilot")
        )


def test_new_seeds_are_distinct_across_experiments():
    from . import stress

    groups = [
        set(range(start, start + n))
        for start, n in (
            (calibrate.START, calibrate.COUNT),
            (calibrate.PILOT, 24),
            (stress.START, stress.COUNT),
            (stress.PILOT, 8),
        )
    ]
    for pilot in (False, True):
        for part, n in T.SIZES.items():
            groups.append(
                {T.fixture(part, i, pilot).seed for i in range(12 if pilot else n)}
            )
    assert sum(len(s) for s in groups) == len(set.union(*groups))
