"""Count a full simulated motion once regardless of the number of views."""

import numpy as np
import pytest
from . import design as D, quality as Q
from .test_fusion import miniature, generate, stack


def test_score_never_touches_reference_or_disabled_measurements():
    m = miniature("short_bias")
    x = stack(generate(n=50, absent=()), generate(n=50, absent=range(51)))

    def compute():
        z = D.prepare(x, m.recipe)
        positions, mass, _ = m.evaluate(x, z)
        return Q.features(x, z, positions, mass)

    before = compute()
    assert (
        before.flagged[1]
        and before.outage[1]
        and before.last_missing[1]
        and before.limited[1]
    )
    x["truth"] = np.array([np.nan])
    x["reference"] = np.array([np.nan])
    x["statistics"][:, :, 1] = 1.0e5
    np.testing.assert_array_equal(compute().data, before.data)


def test_quality_requirements():
    n = len(Q.FIELDS)
    diag = Q.Diagnostic((0.0,) * n, (1.0,) * n, (1.0,) * n, -2.0, 0.1, 3.0)
    bad = np.zeros(2, bool)
    out = diag.radius(Q.Features(np.array([[1000.0] * n, [-100.0] * n]), bad, bad, bad))
    np.testing.assert_allclose(out["scaled"], [6.0, 0.006])
    np.testing.assert_allclose(out["fixed"], 0.1)
    with pytest.raises(ValueError):
        Q.Diagnostic((0.0,) * n, (0.0,) * n, (1.0,) * n, -2.0, 0.1, 3.0)


def test_worst_case_calibration_uses_complete_motions():
    pytest.importorskip("mujoco")
    from . import calibrate

    values = np.arange(100, dtype=float)
    groups = dict(
        full=np.arange(80).reshape(20, 4), single=np.arange(80, 100).reshape(20, 1)
    )
    value, record = calibrate.quantile(values, groups)
    assert record["full"] == dict(motions=20, rank=20, bound=79.0)
    assert record["single"]["rank"] == 20 and value == 99.0
    values[7] = 111
    value, _ = calibrate.quantile(values, groups)
    assert value == 111


def test_choose_gains_without_using_future_view():
    rules = list(D.controls())
    assert len(rules) == 48 and len(set(rules)) == 48
    with pytest.raises(ValueError):
        D.Recipe("tuned", "short", (0.25, 0.5))
    with pytest.raises(ValueError):
        D.Recipe("dense", "short")
