from dataclasses import replace
import numpy as np
import pytest
from rover_dynamics.observations import History, Query
from . import drives, evaluate as v


def request(n=8):
    rng = np.random.default_rng(89872)
    return Query(
        History(
            rng.normal(0.0, 0.18, (n, 20, 2)).astype("f4"),
            rng.normal(0.0, 0.4, (n, 20, 6)).astype("f4"),
            rng.normal(0.0, 0.1, (n, 20)).astype("f4"),
        ),
        np.zeros((n, 30, 2), "f4"),
    )


def test_first_quarter_stable_ties_and_pairing():
    q = request()
    z = np.zeros_like(q.history.actions)
    level, low = v.exposure(z)
    assert not level.any() and np.flatnonzero(low).tolist() == [0, 1]
    v.check_pair(q, v.observe(q, "late"))
    with pytest.raises(ValueError):
        v.check_pair(q, replace(q, plan=q.plan + 0.05))
    with pytest.raises(ValueError):
        v.check_pair(q, replace(q, history=replace(q.history, actions=z)))


def test_diagnostics_only_change_the_specified_signal():
    x = request()
    a = v.observe(x).history
    b = v.observe(x, "bias").history
    c = v.observe(x, "late").history
    np.testing.assert_array_equal(a.encoder, b.encoder)
    np.testing.assert_allclose(b.gyro - a.gyro, 0.08, atol=2e-8)
    np.testing.assert_array_equal(a.encoder[:, 0], c.encoder[:, 0])
    np.testing.assert_array_equal(a.gyro[:, :-1], c.gyro[:, 1:])
    np.testing.assert_array_equal(a.encoder[:, :-1], c.encoder[:, 1:])
    with pytest.raises(ValueError):
        v.observe(x, "unknown")


def test_pair_history_once_across_four_conditions():
    panels = {}
    for i, name in enumerate(drives.PAIRED):
        panels[name] = {m: dict(test=np.arange(5) + i) for m in v.METHODS}
    z = v.combine(panels)
    assert len(z) == len(v.METHODS)
    np.testing.assert_array_equal(z["hybrid"]["test"], np.arange(5) + 1.5)
    del panels["combined"]
    with pytest.raises(ValueError):
        v.combine(panels)


def test_scoring_common_endpoint_and_base_arms():
    q = request()
    y = v.forecasts(q, "ideal", {})
    assert not y.any()
    paths = v.forecasts(q, "physics", {})
    stats = v.measure(paths, y)
    assert stats["objective_m"].mean() > 0.0
    np.testing.assert_allclose(
        stats["objective_m"], stats["position_m"] + 0.4 * stats["yaw_rad"]
    )
