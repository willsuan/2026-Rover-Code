"""Causal, numerical and observation contracts for progress prediction."""

import numpy as np
import pytest
from rover_dynamics.motion import integrate
from visual_response import window, profile
from . import features as F, model as M, capture as A, data as D


def model(kind="persistence"):
    r = np.random.default_rng(525)
    return M.Model(
        kind, {k: r.normal(0.0, 0.3, v).astype("f4") for k, v in M.schema().items()}
    )


def specimen(count=3):
    rng = np.random.default_rng(99)

    def generate(w):
        return rng.uniform(-0.8, 0.8, (count, 20, w)).astype("f4")

    return (
        generate(2),
        generate(3),
        generate(2),
        rng.uniform(size=(count, 20)) > 0.4,
        generate(2),
    )


def test_features_reflect_across_chassis():
    u, x, local, a, q = specimen()
    h = F.channels(u, x, local, a)
    y = F.channels(u[..., ::-1], x * [1.0, -1.0, -1.0], local * [1.0, -1.0], a)
    np.testing.assert_allclose(h, y, rtol=1e-5, atol=1e-6)
    prior = profile.load().condition(window.History(u, x)).predict(q).twist
    normal = F.proposals(h, q, prior)
    reflected = F.proposals(y, q[..., ::-1], prior * [1.0, -1.0, -1.0])
    np.testing.assert_allclose(normal, reflected, atol=1e-6)


def test_only_ground_version_receives_the_extra_channels():
    u, x, local, a, _ = specimen()
    g = np.zeros((3, 20, 20), "f4")
    y = F.channels(u, x, local, a, g)
    g[..., 0] = 1
    g[..., 1] = 0.12
    z = F.channels(u, x, local, a, g)
    for k in F.TYPES:
        assert np.array_equal(F.masked(y, k), F.masked(z, k)) == (k != "ground")
    g[..., 0] = 0
    with pytest.raises(ValueError):
        F.channels(u, x, local, a, g)


@pytest.mark.parametrize("kind", F.TYPES)
def test_counterfactual_suffix_and_branches(kind):
    u, x, local, a, q = specimen(1)
    h = F.channels(u, x, local, a)
    net = model(kind).condition(h)
    forecast = profile.load().condition(window.History(u, x))
    y = np.repeat(q, 4, 0)
    y[1, 9:] = 0.0
    y[2, 9:] = 0.4
    y[3, 9:] = -0.4
    original = forecast.predict(y).twist
    out = net.apply(y, original)
    for v in (out.scale, out.attenuation, out.path):
        for other in v[1:]:
            np.testing.assert_allclose(v[0, :9], other[:9], atol=2e-6)
    assert np.ptp(out.path[:, -1, 0]) > 0.1
    assert np.all(out.scale > 0)
    np.testing.assert_array_equal(out.twist[..., 1:], original[..., 1:])
    assert np.all(out.twist[..., 0] <= original[..., 0])
    idx = original[..., 0] < 0
    np.testing.assert_array_equal(out.twist[..., 0][idx], original[..., 0][idx])
    np.testing.assert_allclose(
        out.path[0], net.apply(q, original[:1]).path[0], atol=1e-6
    )


def test_stationary_or_reversing_vehicle_never_gets_a_new_demand():
    u, x, local, a, q = specimen()
    h = F.channels(u, x, local, a)
    for value in (0.0, -0.2):
        stopped = np.full_like(x, value)
        y = model().condition(h).apply(q, stopped)
        np.testing.assert_array_equal(y.twist, stopped)
        np.testing.assert_array_equal(F.correct(stopped, F.decay(h, 20)), stopped)


def test_fixed_rule_requires_optical_support():
    u, x, local, a, _ = specimen()
    local[..., 0] = 0.7
    x[..., 0] = 0.0
    a[:] = False
    assert not F.decay(F.channels(u, x, local, a), 20).any()
    a[:, -5:] = True
    delta = F.decay(F.channels(u, x, local, a), 20)
    assert np.all(np.diff(delta, axis=1) < 0)
    assert np.all(delta[:, 0] > 0.8)


def test_bad_evidence_is_declined():
    u, x, local, a, q = specimen()
    with pytest.raises(ValueError):
        F.channels(u, x, local, a.astype("f4"))
    with pytest.raises(ValueError):
        F.masked(np.zeros((1, 19, F.WIDTH), "f4"), "direct")
    with pytest.raises(ValueError):
        A.freeze({"truth": x}, None)
    x[1, 15, 2] = np.nan
    with pytest.raises(ValueError):
        F.channels(u, x, local, a)
    with pytest.raises(ValueError):
        F.correct(x, np.full((3, 20), 1.01))
    with pytest.raises(ValueError):
        M.Model("persistence", {})


def test_each_query_uses_the_correct_origin_and_yaw():
    t = np.full((2, 50, 3), (0.6, 0.03, 0.24))
    p = integrate(t)
    y = A.path_windows(p)
    for index in range(A.N):
        np.testing.assert_allclose(y[:, index], p[:, :20], atol=1e-6)
    x = np.broadcast_to(np.arange(50)[None, :, None], (2, 50, 1))
    ends = A.windows(x)[:, -1, 0]
    start = A.windows(x, future=True)[:, 0, 0]
    np.testing.assert_array_equal(ends + 1, start)
    assert start[0] == 20 and start[-1] == 30


def test_scan_matches_scalar_recurrence_and_gradients():
    torch = pytest.importorskip("torch")
    from .train import scan

    rng = np.random.default_rng(38)
    for t in (1, 3, 8, 20):
        initial = rng.random(6)
        levels, weights = rng.random((2, 6, t))
        weights[0] = 1
        weights[-1] = 0
        expected = M.memory(initial, levels, weights)
        x = torch.tensor(levels, requires_grad=True)
        y = scan(torch.tensor(initial[:, None]), x, torch.tensor(weights))
        y.sum().backward()
        np.testing.assert_allclose(y.detach().numpy(), expected, atol=1e-10)
        assert np.isfinite(x.grad.numpy()).all()
        assert np.allclose(expected[0], initial[0])
        np.testing.assert_array_equal(expected[-1], levels[-1])


@pytest.mark.parametrize("kind", F.TYPES)
def test_portable_path_and_differentiable_objective_match(kind):
    torch = pytest.importorskip("torch")
    from .train import Net, encode, score, compare

    torch.set_num_threads(1)
    torch.manual_seed(9)
    u, x, local, a, q = specimen()
    prior = profile.load().condition(window.History(u, x)).predict(q).twist.astype("f4")
    r = D.Rows(F.channels(u, x, local, a), q, prior, prior, integrate(x).astype("f4"))
    net = Net(kind)
    ref = tuple(v.detach().numpy() for v in score(net, encode(r, kind, "cpu")))
    diff = compare(net.export(), r, ref)
    assert max(diff.values()) < 1e-5
