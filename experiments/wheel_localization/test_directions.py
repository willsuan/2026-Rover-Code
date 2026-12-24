import numpy as np
import pytest
from . import signals as S, directions as D
from .test_signals import fake, model


def test_late_and_side_changes_keep_all_other_measurements():
    for k in ("rear", "four", "six"):
        x = S.Evidence.select(fake(11, 50), k)
        y, side, idx = D.corruption(x, "test", "late")
        n = len(side)
        for i in range(n):
            z = x.wheels[i].copy()
            z[20:, idx[i]] *= -1
            np.testing.assert_array_equal(z, y.wheels[i])
        z, q, _ = D.corruption(x, "test", "side")
        assert np.array_equal(side, q)
        groups = z.wheels.reshape(n, 50, 2, -1)
        truth = x.wheels.reshape(n, 50, 2, -1)
        for i in range(n):
            np.testing.assert_array_equal(groups[i, :, q[i]], -truth[i, :, q[i]])
            np.testing.assert_array_equal(groups[i, :, 1 - q[i]], truth[i, :, 1 - q[i]])
        assert np.array_equal(x.u, z.u) and np.array_equal(x.omega, z.omega)


def test_timing_excludes_alarm_before_injection_and_late_alarm():
    a = np.zeros((5, 10, 2), dtype=bool)
    for i in range(4):
        a[i, [3, 4, 5, 6][i], i % 2] = True
    large = np.zeros((5, 10), dtype=bool)
    large[:, 5] = True
    d = D.check(a, np.zeros(5, int), 4, large, np.ones(5, bool))
    assert d["alerts"] == 4 and d["before_fault"] == 1
    assert d["risk_warned"] == 2 and d["risk_strictly_earlier"] == 1
    assert d["wrong_side"] == 2 and d["missed_visible"] == 2
    with pytest.raises(ValueError):
        D.first(np.zeros((4, 3)))


def test_idle_includes_zero_demand_as_a_miss():
    x = S.Evidence.select(fake(4, 50) * 0.0, "six")
    z = D.measure(x, np.zeros((4, 50, 3)), model(), "test", "reversed")
    assert z["n"] == 4 and z["moved"] == 0
    assert all(
        d["alerts"] == 0 and d["elapsed_ms"] is None for d in z["flags"].values()
    )
