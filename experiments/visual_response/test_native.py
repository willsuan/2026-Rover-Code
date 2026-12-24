"""Numerical, shape, causality and immutable-history checks for C++ replay."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
from . import native as N, profile, predict, window, features
from .test_models import model


@pytest.fixture
def core():
    return pytest.importorskip("_camera_response")


def examples(n, t):
    rng = np.random.default_rng(118 + n + t)
    h = window.History(
        rng.uniform(-1.2, 1.2, (1, 20, 2)).astype("f4"),
        rng.uniform(-1.1, 1.1, (1, 20, 3)).astype("f4"),
    )
    u = rng.uniform(-0.94, 0.94, (n, t, 2)).astype("f4")
    for i in range(1, n):
        end = i % (t + 1)
        u[i, :end] = u[0, :end]
    return h, u


@pytest.mark.parametrize("math", [True, False])
@pytest.mark.parametrize("sharing", [True, False])
@pytest.mark.parametrize("shape", [(1, 1), (3, 20), (21, 20), (40, 30), (256, 1)])
def test_published_model(core, math, sharing, shape):
    h, u = examples(*shape)
    ref = profile.load()
    alternative = N.Model(ref, rational=math, share=sharing)
    base = ref.condition(h)
    measured = alternative.condition(h)
    np.testing.assert_allclose(
        base.state, measured.session.state, atol=4.0e-6, rtol=2.0e-5
    )
    a = base.predict(u)
    b, count = measured.evaluate(u)
    assert u.shape[1] <= count <= u.shape[0] * u.shape[1]
    if not sharing:
        assert count == u.shape[0] * u.shape[1]
    np.testing.assert_allclose(a.path, b.path, atol=3.0e-6, rtol=2.0e-5)
    np.testing.assert_allclose(a.twist, b.twist, atol=4.0e-6, rtol=2.0e-5)
    np.testing.assert_allclose(
        b.path * features.SIGN,
        alternative.condition(h.reflect()).predict(u[..., ::-1]).path,
        atol=3.0e-6,
        rtol=2.0e-5,
    )


def test_one_distinct_prefix_chain_and_no_rejoining(core):
    net = N.Model(profile.load())
    h, u = examples(4, 20)
    state = net.condition(h)
    repeated = np.repeat(u[:1], 4, axis=0)
    assert state.evaluate(repeated)[1] == 20
    changed = repeated.copy()
    changed[1, 3, 0] -= 0.04
    changed[2, 3, 0] += 0.04
    a, n = state.evaluate(changed)
    assert n == 20 + 2 * 17
    np.testing.assert_allclose(
        a.path[:, :3], state.predict(changed[:, :3]).path, atol=5.0e-7
    )
    np.testing.assert_allclose(a.path[0], a.path[3], atol=1.0e-7)
    assert np.max(abs(a.path[0] - a.path[1])) > 1.0e-5
    np.testing.assert_allclose(
        a.path[::-1], state.predict(changed[::-1]).path, atol=3.0e-6
    )


def test_input_and_report_ownership(core):
    h, u = examples(21, 20)
    net = N.Model(model("recurrent"))
    state = net.condition(h)
    a = state.predict(u).path.copy()
    h.actions[:] = 0
    h.motion[:] = 0
    state.session.state[:] = 0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for x in pool.map(state.predict, [u] * 9):
            np.testing.assert_array_equal(a, x.path)
    assert not net.condition(h).predict(np.zeros_like(u)).path.any()
    with pytest.raises(ValueError):
        state.predict(np.zeros((257, 20, 2), np.float32))
    with pytest.raises(ValueError):
        net.condition(
            window.History(np.tile(h.actions, (2, 1, 1)), np.tile(h.motion, (2, 1, 1)))
        )


@pytest.mark.parametrize(
    "error", ["float64", "nan", "size", "count", "shape", "type", "corrupt"]
)
def test_native_boundary_rejects_incorrect_layout_or_values(core, error):
    x = {k: v.copy() for k, v in profile.load().weights.items()}
    k = "step.weight_ih_l0"
    if error == "float64":
        x[k] = x[k].astype(float)
    elif error == "nan":
        x[k][0, -1] = np.nan
    elif error == "size":
        x[k] = np.zeros((144, 61), np.float32)
    elif error == "count":
        del x[k]
    elif error == "shape":
        x[k] = x[k].T
    elif error == "type":
        x[k] = x[k].tolist()
    else:
        x["seed.bias"][0] = 101.0
    with pytest.raises((ValueError, TypeError)):
        core.Standard(x)


def test_raw_session_checks_embedding(core):
    engine = core.Rational(profile.load().weights)
    hist = np.zeros((2, 20, 14), np.float32)
    stats = np.zeros((2, 14), np.float32)
    s = engine.condition(hist, stats)
    for a in [
        hist.astype(float),
        hist[:, :, :13].copy(),
        hist[:, :0],
        hist + np.inf,
        hist + 129.0,
        np.zeros((1, 31, 14), np.float32),
    ]:
        with pytest.raises((TypeError, ValueError)):
            s.forecast(a, True)
    with pytest.raises(ValueError):
        engine.condition(hist + 4.1, stats)
    with pytest.raises(ValueError):
        engine.condition(hist, np.full_like(stats, np.inf))


def test_model_family_contract():
    with pytest.raises(ValueError):
        N.Model(model("linear"))
    with pytest.raises(ValueError):
        N.Model(model("recurrent"), share=1)
    with pytest.raises(ValueError):
        N.Model(predict.Model)
