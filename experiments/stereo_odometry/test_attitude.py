from dataclasses import replace
import math

import numpy as np
import pytest

from .attitude import Attitude, Reading, exp, sun_at
from .aiding import apply
from .motion import transform

T = 1_000_000
LAT = math.radians(75.36)


def test_level_truth_and_interpolation():
    a = Attitude(T, np.eye(3), LAT)
    rot = exp([0.1, -0.2, 0.0])
    inc = transform(rot, [0.2, 0.1, 0.0])
    g = exp([0.05, -0.1, 0.0]).T @ np.array([0.0, 0.0, -1.0])
    reading = Reading(T + 250_000, "tilt", tuple(g))
    out = a.step(T + 500_000, inc, [reading])
    np.testing.assert_allclose(out, inc, atol=1e-9)
    assert a.counts["tilt"] == 1


def test_rotation_drift_corrected_without_touching_translation():
    a = Attitude(T, np.eye(3), LAT)
    e = transform(exp([0.004, 0.0, 0.0]), [0.01, -0.01, 0.15])
    acc = np.eye(4)
    for k in range(1, 101):
        t = T + 1_000_000 * k
        out = a.step(t, e, [Reading(t, "tilt", (0.0, 0.0, -1.0))])
        np.testing.assert_array_equal(out[:3, 3], e[:3, 3])
        acc = acc @ out
    assert abs(acc[1, 2]) < 0.055
    np.testing.assert_allclose(acc[:3, :3], a.rotation, atol=1e-8)
    a.step(t + 1, np.eye(4), [Reading(t + 1, "tilt", (0.0, 0.0, 1.0))])
    assert a.counts["outlier_tilt"] == 1


def test_duplicate_or_future_measurements_fail_without_partial_commit():
    a = Attitude(T, np.eye(3), LAT)
    t = T + 1_000_000
    ok = Reading(t, "tilt", (0.0, 0.0, -1.0))
    for events in (
        [ok, ok],
        [ok, replace(ok, time_us=t + 1)],
        [ok, Reading(t - 1, "sun", (1.0, 0.0, 0.0))],
    ):
        with pytest.raises(ValueError, match="attitude_order"):
            a.step(t, np.eye(4), events)
        assert a.previous == T and not a.counts
    with pytest.raises(ValueError):
        a.step(T + 4_000_000, np.eye(4), [])
    with pytest.raises(ValueError):
        replace(ok, camera_vector=(1.0, 1.0, 0.0))
    a.step(t, np.eye(4), [ok])
    with pytest.raises(ValueError, match="attitude_order"):
        a.step(t + 10000, np.eye(4), [ok])


def test_sun_heading_requires_early_anchor():
    a = Attitude(T, np.eye(3), LAT, sun_gain=0.08)
    b = Attitude(T, np.eye(3), LAT, sun_gain=0.08)
    base = np.array([1.0, 0.0, 0.0])
    for k in range(1, 41):
        t = T + k * 1_000_000
        q = Reading(t, "sun", tuple(sun_at(base, k, LAT)))
        step = transform(exp((0.0, 0.0, 0.002)), np.zeros(3))
        a.step(t, step, [q])
        b.step(t, step, [q] if k > 2 else [])
    assert a.counts["anchor"] == 1 and a.counts["sun"] == 39
    assert b.counts["no_initial_sun"] == 38
    assert abs(a.rotation[1, 0]) < abs(b.rotation[1, 0]) * 0.5
    assert b.rotation[1, 0] == pytest.approx(math.sin(0.08))


def test_sensor_aiding_does_not_recreate_missing_visual_steps():
    good = dict(accepted=True, solve_ns=100, transform=np.eye(4).tolist())
    failed = dict(accepted=False, solve_ns=90)
    rows = [dict(methods={"camera": v}) for v in (good, failed, good)]
    result, _ = apply(
        rows, "camera", np.eye(3), [T, T + 100, T + 200, T + 300], [], 0.0
    )
    assert [s["accepted"] for s in result] == [True, False, False]
