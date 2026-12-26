"""Historical control and delivery checks on manufactured camera sessions."""

import numpy as np
import pytest

from rover_replay.records import canonical, digest
from ..direction_faults.test_arrivals import sample
from . import calibration, study


def test_full_comparison_preserves_original_sensors():
    session = sample(31)
    models = calibration.models(250, 0.01)
    for fault in study.arrivals.SCENARIOS:
        events, receipt = study.deliver(session, fault)
        expected = study.arrivals.evaluate(session, fault)
        previous = dict(
            identity=dict(
                camera=session.inputs,
                initial=digest(canonical(session.initial.tolist())),
            ),
            result=expected,
        )
        forecast, _ = study.predict(session, events, "steady", models)
        study.control(session, previous, events, receipt, forecast)
        with pytest.raises(ValueError, match="historical"):
            study.control(session, previous, events, receipt, dict(forecast, path=[]))
    assert len(set(study.cases())) == 2 * 4 * 2 * 12


def test_missing_tilt_preserves_all_control_paths():
    session = sample(21)
    models = calibration.models(250, 0.01)
    for fault in ("no_tilt", "no_vectors"):
        packets, _ = study.deliver(session, fault)
        plain = study.predict(session, packets, "steady", models)[0]
        if fault == "no_vectors":
            assert study.blind(session) == plain["path"]
        else:
            assert packets.edits["omitted_tilt"] == len(session.turns)
            assert packets.counts().get("sun", 0) > 0
        for name in study.names(fault):
            entry, times = study.predict(session, packets, name, models, timed=True)
            assert entry["path"] == plain["path"]
            assert len(times) == session.intervals and min(times) > 0


def test_symmetric_vertical_bias_leaves_sun_and_clocks_alone():
    session = sample(90)
    clean = study.deliver(session, "clean")[0]
    plus = study.deliver(session, "plus")[0]
    minus = study.deliver(session, "minus")[0]
    for i, (batch, pos, neg) in enumerate(
        zip(clean.batches, plus.batches, minus.batches, strict=True)
    ):
        for old, a, b in zip(batch, pos, neg, strict=True):
            assert old.time_us == a.time_us == b.time_us
            if old.source == "sun" or i < 30:
                assert old == a == b
            else:
                assert a.camera_vector[1] == pytest.approx(np.sin(np.deg2rad(1)))
                assert b.camera_vector[1] == pytest.approx(-a.camera_vector[1])


def test_three_dimensional_and_horizontal_criteria_are_independent():
    from . import score

    ref = dict(
        rms_xy_m=0.5,
        end_xy_m=0.7,
        rms_xyz_m=1.0,
        end_xyz_m=1.2,
        rms_z_m=0.8,
        p95_z_m=1.0,
        bearing95_deg=0.4,
        p95_10_mm=50.0,
        p95_25_mm=90.0,
        success10=450,
        count10=500,
        intervals=800,
    )
    good = dict(ref, rms_z_m=0.65, p95_z_m=0.81)
    pairs = {v: (ref, good) for v in score.faults.VIEWS}
    assert score.compare(pairs)["passed"]
    for key, value in (
        ("end_xy_m", 0.8),
        ("end_xyz_m", 1.5),
        ("rms_z_m", 0.79),
        ("success10", 430),
    ):
        changed = dict(pairs, original=(ref, dict(good, **{key: value})))
        assert not score.compare(changed)["passed"]
