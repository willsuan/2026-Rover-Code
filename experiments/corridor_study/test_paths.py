import numpy as np
import pytest

from . import paths as p
from trajectory_study.route import Route, local, MOVING, MAX_SPEED


def test_control_nodes_and_clamped_slopes():
    u, a, d = p.basis()
    np.testing.assert_allclose(
        a[::24], np.vstack([np.zeros(3), np.eye(3), np.zeros(3)]), atol=2e-14
    )
    assert not d[[0, -1]].any()
    np.testing.assert_allclose(np.gradient(a, u, axis=0)[1:-1], d[1:-1], atol=0.025)
    c = p.candidates()
    assert np.array_equal(c[0], np.zeros(3)) and len(c) == 13**3
    assert not c.flags.writeable and not a.flags.writeable


def test_base_curve_and_mirrored_candidates():
    first = Route(3.0, 0.38, -0.14)
    second = Route(3.0, -0.38, 0.14)
    control = np.array([[0.0, 0.0, 0.0], [0.18, -0.1, -0.23]])
    a = p.geometry(first, control)
    b = p.geometry(second, -control)
    np.testing.assert_allclose(a.path, b.path * [1, -1, -1])
    np.testing.assert_allclose(a.demand, b.demand)
    u = p.basis()[0]
    y = 0.5 * 0.38 * (1 - np.cos(np.pi * u)) - 0.14 * np.sin(np.pi * u) ** 2
    np.testing.assert_allclose(a.path[0, :, 1], y)
    np.testing.assert_allclose(
        a.path[1, ::24, 1] - y[::24], [0, 0.18, -0.1, -0.23, 0], atol=1e-9
    )
    for k in range(2):
        np.testing.assert_allclose(
            a.path[k, [0, -1]], [[0, 0, 0], [3, 0.38, 0]], atol=1e-9
        )


def test_timing_budget_and_terminal_reference():
    curve = p.geometry(Route(2.86, -0.25, 0.12))
    ids = np.flatnonzero(curve.demand < 0.90 * p.DT * p.ramp(10).sum())
    for j in ids[::15]:
        c = p.schedule(curve, int(j))
        v, w = c.feedforward.T
        assert (v + abs(w) * p.EFFECTIVE_HALF_TRACK).max() <= 0.90 + 1e-12 < MAX_SPEED
        origin = np.array([0.2, 0.1, -0.08])
        goal = c.target(MOVING - 2, origin)
        np.testing.assert_allclose(goal.path[:3], local(c.poses[-3:], origin))
        assert np.all(goal.path[2:] == goal.path[2])
        assert np.all(goal.rates[2:] == 0)
        assert np.allclose(c.poses[-1], [2.86, -0.25, 0])
        assert len(goal.path) == 21
        with pytest.raises(ValueError):
            c.target(31, origin)


def test_invalid_curves_and_ramps():
    for invalid in (True, 2, 19, 3.5):
        with pytest.raises(ValueError):
            p.ramp(invalid)
    for c in (
        np.zeros((0, 3)),
        np.zeros((1, 2)),
        np.full((2, 3), np.nan),
        np.full((1, 3), 1.1),
    ):
        with pytest.raises(ValueError):
            p.geometry(Route(2.6, 0.0, 0.0), c)
