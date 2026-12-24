"""Forecast agreement, causality, symmetry and selector integrity checks."""

import io
from types import SimpleNamespace

import numpy as np
import pytest
from rover_dynamics import motion
from rover_dynamics.observations import History, Query
from response_study import predict as recurrent
from . import cache, features, experts, predict as p, confirm, timing


def fixture(n=4):
    rng = np.random.default_rng(4936)

    def rand(shape):
        return rng.uniform(-0.6, 0.6, shape).astype("f4")

    h = History(rand((n, 20, 2)), rand((n, 20, 6)), rand((n, 20)))
    return Query(h, rand((n, 30, 2)))


def model(kind="shared"):
    rng = np.random.default_rng(73)

    def rand(shape):
        return rng.normal(0, 0.02, shape).astype("f4")

    random_net = recurrent.Model(
        "hybrid", 8, {k: rand(shape) for k, shape in recurrent.shape(8).items()}, "test"
    )
    gate = p.Gate(
        kind,
        {k: rand(shape) for k, shape in p.VARIANTS[kind].dimensions.items()},
        np.zeros(features.WIDTH, "f4"),
        np.ones(features.WIDTH, "f4"),
    )

    # A deliberately asymmetric expert exercises the reflected evaluation.
    class Local:
        def condition(self, h):
            def forward(u):
                x = u[:, :, 0] + h.gyro[:, -1:]
                return SimpleNamespace(twist=np.stack([x, x + 1.0, x - 0.2], axis=-1))

            return SimpleNamespace(predict=forward)

    return p.Model(
        gate,
        {
            name: Local() if name in experts.LOCAL else random_net
            for name in gate.arch.names
        },
        "test",
    )


def test_features_with_immobile_and_corrupted_readings():
    q = fixture()
    x = features.describe(q.history)
    assert (
        x.shape == (4, len(features.NAMES))
        and len(set(features.NAMES)) == features.WIDTH
    )
    np.testing.assert_allclose(x, features.describe(q.history.mirrored()), atol=1.0e-6)
    zero = History(*(np.zeros_like(v) for v in vars(q.history).values()))
    rest = features.describe(zero)
    assert rest[:, features.NAMES.index("low_effort")].min() == 1.0
    assert rest[:, features.NAMES.index("delay_sd_mean")].min() > 0.04
    q.history.gyro[1, -1] = np.nan
    with pytest.raises(ValueError):
        features.describe(q.history)


@pytest.mark.parametrize("kind", p.VARIANTS)
def test_model_symmetry_prefix_and_batch(kind):
    q = fixture()
    net = model(kind)
    actual = net.predict(q)
    flipped = net.predict(q.mirrored())
    np.testing.assert_allclose(flipped.path, actual.path * experts.SIGN, atol=1e-6)
    h = q.history.take(slice(0, 1))
    ctx = net.condition(h)
    y = ctx.predict(q.plan)
    np.testing.assert_allclose(y.path[0], actual.path[0], atol=1e-6)
    np.testing.assert_allclose(
        ctx.predict(q.plan[:, :7]).path, y.path[:, :7], atol=1e-6
    )
    changed = q.plan.copy()
    changed[:, 7:] = 0.25
    np.testing.assert_allclose(
        ctx.predict(changed).twist[:, :7], y.twist[:, :7], atol=1e-6
    )
    assert np.allclose(ctx.weights.sum(1), 1.0)
    with pytest.raises(ValueError):
        ctx.predict(changed * 10)
    with pytest.raises(ValueError):
        ctx.predict(changed[:, :0])


@pytest.mark.parametrize("kind", p.VARIANTS)
def test_gradient_model_and_se2_match_portable(kind):
    torch = pytest.importorskip("torch")
    from . import fit

    torch.manual_seed(615)
    arch = p.VARIANTS[kind]
    net = fit.Network(arch)
    x = features.describe(fixture().history)
    encoded = fit.export(
        net, np.zeros(features.WIDTH, "f4"), np.ones(features.WIDTH, "f4")
    )
    copy = p.unpack(encoded, kind)
    w = net(torch.from_numpy(x.clip(-5.0, 5.0)))
    out = copy.probabilities(x)
    np.testing.assert_allclose(w.detach().numpy(), out, atol=1e-6)
    forecast = torch.randn(4, len(arch.names), 30, 3)
    a = fit.path(forecast, w)
    b = motion.integrate(p.combine(forecast.numpy(), out))
    np.testing.assert_allclose(a.detach().numpy(), b, atol=1e-6)
    loss = fit.objective(a, torch.zeros_like(a))
    loss.backward()
    assert all(torch.isfinite(z.grad).all() for z in net.parameters())


def test_weights_and_archive_layout():
    a = np.ones((4, 2, 30, 3))
    for w in (
        np.zeros((1, 2, 3)),
        np.array([[[1.2] * 3, [-0.2] * 3]]),
        np.full((1, 2, 3), np.nan),
    ):
        with pytest.raises(ValueError):
            p.combine(a, w)
    gate = model().gate
    buf = io.BytesIO()
    np.savez(buf, mean=gate.mean, scale=gate.scale, extra=np.ones(3), **gate.weights)
    with pytest.raises(ValueError, match="archive"):
        p.unpack(buf.getvalue(), "shared")
    with pytest.raises(ValueError, match="normalization"):
        p.Gate("shared", gate.weights, gate.mean, np.zeros_like(gate.scale))
    with pytest.raises(ValueError, match="incorrect specialists"):
        p.Model(gate, {}, "test")


def test_cache_preserves_labels_and_proposals_across_faults():
    q = fixture()
    a = cache.observed(q, 482, "clean")
    b = cache.observed(q, 482, "late")
    c = cache.observed(q, 482, "bias")
    np.testing.assert_array_equal(a.history.encoder[:, :-1], b.history.encoder[:, 1:])
    np.testing.assert_allclose(c.history.gyro - a.history.gyro, 0.08, atol=1e-6)
    for v in (a, b, c):
        np.testing.assert_array_equal(v.history.actions, q.history.actions)
        np.testing.assert_array_equal(v.plan, q.plan)
    with pytest.raises(ValueError):
        cache.observed(q, 482, "unknown")


def test_selector_sensitivity_and_index_weights():
    b = SimpleNamespace(
        requests=np.zeros((4, 20, 2)),
        x=np.zeros((4, features.WIDTH)),
        forecasts=np.ones((4, 4, 30, 3)),
    )
    b.forecasts[:, 0] = 0.2
    b.requests[1:3, 3, :] = 0.1
    b.x[2, features.NAMES.index("delay_mean")] = 0.3
    np.testing.assert_array_equal(confirm.heuristic(b)[:, 0, 0], [1.0, 0.2, 1.0, 1.0])
    data = [[[1000000, 3500000] for k in timing.TRIALS] for _ in range(20)]
    assert timing.summarize(data)["hybrid"]["total_ms"]["median"] == 4.5
    data[2][1][1] = 0
    with pytest.raises(ValueError):
        timing.summarize(data)
