from dataclasses import replace
import numpy as np
import pytest

from .context import Context, reflected
from .forecast import Ensemble, assess, calibrate, fit_scale, scale
from .predict import Model, shapes
from .test_kinematics import fixture


def test_joint_rank_uses_worst_row_and_both_coordinates():
    a = np.ones((30, 2))
    a[22, 1] = 4
    a[26, 0] = 6
    assert calibrate(a, np.ones_like(a)) == 6
    assert calibrate(a, np.ones_like(a), 0.8) == 4
    with pytest.raises(ValueError):
        calibrate(a[:18], np.ones((18, 2)))
    with pytest.raises(ValueError):
        calibrate(a, np.zeros_like(a))
    with pytest.raises(ValueError):
        calibrate(a[:-1], np.ones_like(a[:-1]))
    a[1, 0] = np.nan
    with pytest.raises(ValueError):
        calibrate(a, np.ones_like(a))


def test_coverage_only_counts_joint_success():
    a = np.full((9, 2), 0.11)
    r = np.full((9, 2), 0.12)
    r[[0, 1, 7], [1, 1, 0]] = 0.10
    r[2, 1] = np.pi
    result = assess(a, r)
    assert result["covered_groups"] == 1 and result["covered_windows"] == 6
    assert result["full_circle"] == 1


def test_ensemble_reflection_and_independence():
    d = fixture()
    key = "hd2_snow"
    ctx = replace(Context.fit(d), name=key)
    params = {k: np.zeros(v, np.float32) for k, v in shapes(4).items()}
    m = Model({key: ctx}, params, "one", {})
    with pytest.raises(ValueError):
        Ensemble([m, m])
    with pytest.raises(ValueError, match="weights"):
        Ensemble([m, replace(m, identity="another")])
    p = {**params, "decode.2.bias": np.arange(5, dtype=np.float32) * 0.01}
    other = replace(m, state=p, identity="two")
    with pytest.raises(ValueError, match="calibration"):
        Ensemble([m, replace(other, context={key: replace(ctx, turn=ctx.turn + 0.1)})])
    ensemble = Ensemble([m, other])
    pred = ensemble.predict(key, d.query)
    flip = ensemble.predict(key, reflected(d.query))
    np.testing.assert_allclose(flip.path, pred.path * [1, -1, -1], atol=1e-9)
    np.testing.assert_allclose(flip.factors, pred.factors, atol=1e-9)
    beta = fit_scale([(d, pred)])
    assert (scale(pred, beta) > 0).all()
    np.testing.assert_allclose(scale(pred, None)[0], pred.units)
