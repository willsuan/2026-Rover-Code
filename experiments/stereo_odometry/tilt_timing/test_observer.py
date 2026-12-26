"""Synthetic clocks, rotation transport, event age and strict controls."""

from math import radians

import numpy as np
import pytest

from .. import attitude
from ..sky import estimator, methods, sun
from . import observer as o


def step(v=(0.0, 0.0, 0.0), distance=0.15):
    out = np.eye(4)
    out[:3, :3] = attitude.exp(v)
    out[2, 3] = distance
    return out


def tilt(stamp, vec=estimator.DOWN):
    return attitude.Reading(stamp, "tilt", tuple(map(float, vec)))


def test_zero_and_absent_tilt_are_bit_identical_to_steady():
    true = attitude.exp([0.02, -0.1, 0.25])
    for case in ("both", "empty", "sun"):
        options = o.Options() if case == "both" else o.Options(1050, 0.01, 10)
        candidate = o.Reader(0, true, options)
        ref = estimator.Filter(0, true, sun.DEVON, methods.CANDIDATES["steady"])
        for i in range(1, 20):
            t = 200_000 * i
            m = step((0.01, -0.025, 0.006))
            events = (
                [tilt(t - 10_000, true.T @ estimator.DOWN)] if case == "both" else []
            )
            if case != "empty":
                events.append(attitude.Reading(t, "sun", tuple(sun.DEVON.direction(t))))
            np.testing.assert_array_equal(
                candidate.step(t, m, events), ref.step(t, m, events)
            )
        assert candidate.reference.counts == ref.counts


def test_known_positive_lag_corrects_at_delivery_without_revising_a_position():
    reader = o.Reader(0, np.eye(3), o.Options(300))
    start = step((0.06, 0.0, 0.0))
    first = reader.step(200_000, start, [])
    second = reader.step(
        400_000,
        start,
        [tilt(400_000, attitude.exp([-0.03, 0.0, 0.0]) @ estimator.DOWN)],
    )
    np.testing.assert_array_equal(first, start)
    np.testing.assert_allclose(second, start, atol=1e-12)
    assert reader.reference.counts["tilt"] == reader.extra["transported"] == 1


def test_negative_lag_waits_for_corrected_timestamp():
    reader = o.Reader(0, np.eye(3), o.Options(-300))
    for t in (200_000, 400_000):
        result = reader.step(t, step(), [tilt(t)] if t == 200_000 else [])
        np.testing.assert_array_equal(result, step())
        assert len(reader.pending) == 1 and reader.reference.counts["tilt"] == 0
    reader.step(600_000, step(), [])
    assert reader.reference.age["tilt"] == 500_000
    assert not reader.pending


def test_stale_and_unsupported_are_distinct_and_errors_latch():
    reader = o.Reader(0, np.eye(3), o.Options(250))
    reader.step(200_000, step(), [tilt(100_000)])
    reader.step(400_000, step(), [tilt(150_000)])
    assert reader.extra == dict(before_history=1, stale_input=1)
    with pytest.raises(ValueError, match="order"):
        reader.step(600_000, step(), [tilt(700_000)])
    with pytest.raises(ValueError, match="aborted"):
        reader.step(600_000, step(), [])
    with pytest.raises(ValueError, match="clock"):
        o.Reader(0, np.eye(3), o.Options()).step(3_000_001, step(), [])
    with pytest.raises(ValueError, match="attitude_reading"):
        tilt(10, [0.0, 0.0, float("nan")])


def test_robust_history_pitch_and_freshness():
    direction = attitude.exp([0.1, -0.1, 0.0]) @ estimator.DOWN
    error = attitude.exp([0.3, 0.05, 0.0]) @ estimator.DOWN
    center, weight = o.robust_mean([direction] * 9 + [error])
    assert 8 < weight < 10
    assert np.linalg.norm(center - direction) < 0.003
    np.testing.assert_allclose(
        attitude.exp(o.minimal(direction, estimator.DOWN)) @ direction,
        estimator.DOWN,
        atol=1e-10,
    )
    reader = o.Reader(0, np.eye(3), o.Options(0, radians(0.5), 10))
    rotation = np.eye(3)
    for t in range(1, 13):
        events = [tilt(t * 1_000_000)] if t <= 6 else []
        result = reader.step(t * 1_000_000, step(), events)
        np.testing.assert_array_equal(result[:3, 3], step()[:3, 3])
        rotation = rotation @ result[:3, :3]
        desired = attitude.exp([radians(0.5), 0.0, 0.0]) if t <= 11 else np.eye(3)
        np.testing.assert_allclose(rotation, desired, atol=1e-10)
    assert reader.extra["history_steps"] == 9
