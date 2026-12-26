"""Physical sign, covariance and missing-measurement checks for gravity drift."""

from math import radians

import numpy as np
import pytest

from .. import attitude
from ..sky import estimator, methods, sun
from . import drift, validation
from .test_observer import step, tilt


def test_normalized_transition_matches_central_differences():
    g = attitude.unit(np.array([0.1, 0.94, 0.2]))
    turn = attitude.exp([-0.04, 0.03, 0.01])
    state = np.r_[g, 0.002]
    _, matrix = drift.propagation(g, state[3], turn, 0.21)

    def evaluate(s):
        return drift.propagation(s[:3], s[3], turn, 0.21)[0]

    for i, inc in enumerate(np.eye(4) * 1.0e-6):
        numerical = (evaluate(state + inc) - evaluate(state - inc)) / (2.0e-6)
        np.testing.assert_allclose(matrix[:3, i], numerical, atol=1.0e-8)


def test_measurement_sees_drift_in_camera_coordinates():
    initial = attitude.exp([-np.pi / 2, 0.0, 0.0])
    observer = drift.Gravity(0, initial, False)
    reading = initial.T @ estimator.DOWN
    slip = radians(0.025)
    for i in range(1, 901):
        time = i * 250_000
        packet = [tilt(time, reading)] if i % 4 == 0 else []
        observer.step(time, step([slip * 0.25, 0.0, 0.0], distance=0.25), packet)
    assert observer.bias < 0 and abs(observer.bias + slip) < radians(0.005)
    np.testing.assert_allclose(observer.vector, reading, atol=0.0005)
    assert np.linalg.eigvalsh(observer.covariance).min() > -1.0e-10


def test_stationary_requires_sustained_low_motion():
    reader = drift.Reader(0, np.eye(3), "stationary")
    for t in range(1, 7):
        reader.step(t * 250_000, step(distance=0.0), [tilt(t * 250_000)])
    assert reader.diagnostics()["secondary"]["stationary"] == 1
    reader.step(1_750_000, step(distance=0.2), [tilt(1_750_000)])
    assert reader.diagnostics()["secondary"]["stationary"] == 1
    with pytest.raises(ValueError):
        reader.step(1_750_000, step(), [])
    with pytest.raises(ValueError, match="aborted"):
        reader.step(2_000_000, step(), [])


@pytest.mark.parametrize("method", drift.NAMES)
def test_no_direction_information_preserves_every_orientation(method):
    initial = attitude.exp([0.2, 0.1, 0.3])
    reader = drift.Reader(0, initial, method)
    steady = estimator.Filter(0, initial, sun.DEVON, methods.CANDIDATES["steady"])
    for i in range(1, 14):
        raw = step([0.0, 0.005, -0.0003])
        stamp = i * 125_000
        np.testing.assert_array_equal(
            reader.step(stamp, raw, []), steady.step(stamp, raw, [])
        )


def test_grouped_selection_requires_two_routes():
    scores = {
        str(n): {k: {"loss": 1.0} for k in ("steady", *drift.NAMES)}
        for n in (8, 21, 22)
    }
    scores["8"]["camera"]["loss"] = 0.4
    assert not validation.select(scores)["qualified"]
    scores["22"]["camera"]["loss"] = 0.93
    assert validation.select(scores)["qualified"]
