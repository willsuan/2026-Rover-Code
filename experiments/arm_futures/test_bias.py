"""A shared correction can use lift readings but cannot alter release differences."""

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def models():
    from . import bias
    from .test_models import samples

    data = samples()
    arrays, limits = bias.fit(data, replace(data, key="different"), True)
    for k in bias.METHODS:
        x = bias.select(arrays["features"], k)
        inv = bias.factor(x)
        model = bias.Corrector(
            k,
            arrays["mean"],
            arrays["dev"],
            x,
            inv,
            arrays[k],
            limits[k]["constant_mm"],
            limits[k]["multiplier_mm"],
        )
        yield data.observations, model


def test_common_offset_preserves_release_differences_and_masks():
    from . import models as M

    for obs, model in models():
        q = M.requested(obs.state)
        change = torch.tensor([0.0, 0.0, 0.25, -0.5])
        other = replace(obs, actions=obs.actions + change)
        a, b = model.predict(obs), model.predict(other)
        assert np.array_equal(a.scale, b.scale)
        assert np.array_equal(a.offset_mm, b.offset_mm)
        assert np.allclose(b.terminal_mm - a.terminal_mm, [3.0, -6.0], atol=1e-5)
        assert np.allclose(
            a.terminal_mm[:, 1] - a.terminal_mm[:, 0],
            b.terminal_mm[:, 1] - b.terminal_mm[:, 0],
            atol=1e-5,
        )
        slots = a.rank(q).choice(obs.mask)
        assert (slots[0] == -1).all() and (slots[1:] < 3).all()
        with pytest.raises(ValueError):
            a.rank(q * 2.0)


def test_ablation_kernel_cannot_receive_removed_inputs():
    for obs, model in models():
        actual = model.predict(obs)
        alternate = replace(obs, images=obs.images.flip(1))
        if model.method == "state":
            alternate = replace(alternate, history=obs.history * 7.0)
        if model.method == "servo":
            alternate = replace(alternate, state=obs.state + 10.0)
        repeated = model.predict(alternate)
        assert np.array_equal(actual.scale, repeated.scale)
        assert np.array_equal(actual.offset_mm, repeated.offset_mm)


def test_fit_counts_each_verified_lift_once_and_discards_unverified_rows():
    from . import bias
    from .test_models import samples

    case = samples()
    case.outcomes[1, 1:, 2] = 0
    case.outcomes[1, 1:, :2] = 40
    active, y = bias.targets(case)
    assert active.sum() == len(y) == 5
    assert np.allclose(y, 0.24, atol=1e-6)
    with pytest.raises(ValueError, match="overlapping"):
        bias.fit(case, case, True)


def test_calibration_uses_the_worst_verified_error_for_each_start():
    from . import bias

    ok = np.array([[True, False], [True, True], [False, False]])
    xy = np.array([[[1, 0], [50, 0]], [[2, 0], [3, 4]], [[30, 40], [60, 80]]])
    v = bias.maxima(xy, np.zeros_like(xy), ok)
    assert np.array_equal(v, [1, 5])
    with pytest.raises(ValueError):
        bias.calibrate(v, np.ones_like(v), False)
    limits = bias.calibrate(np.arange(1, 20), np.full(19, 2.0), False)
    assert limits == dict(n=19, rank=18, constant_mm=18, multiplier_mm=9)


def test_kernel_cholesky_matches_direct_regularized_solution():
    from . import bias

    rng = np.random.default_rng(14)
    x, y = rng.normal(size=(11, 5)), rng.normal(size=(11, 2))
    x[2] = x[8]
    kernel = bias.kernel(x, x)
    inverse = bias.factor(x)
    alpha = inverse.T @ (inverse @ y)
    assert np.allclose((kernel + bias.RIDGE * np.eye(len(x))) @ alpha, y)
    assert np.allclose(np.diag(kernel), 2.0 + np.square(x).sum(1))
