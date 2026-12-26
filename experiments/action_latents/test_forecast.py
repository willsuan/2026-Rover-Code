"""Ground truth is allowed in assertions, never in World.forward."""

from dataclasses import replace
import copy
import numpy as np
import pytest
import torch

from . import capacity, fit, network, objectives, table

torch.set_num_threads(1)


def data(n=5):
    rng = np.random.default_rng(713)

    def normal(*shape):
        return rng.normal(0, 0.1, (n, *shape)).astype("f")

    a = normal(7, 20, 2)
    a[:, :, :, 1] = np.linspace(-0.2, 0.2, 7)[None, :, None]
    a[:, :, :, 0] = 0
    sample = dict(
        plans=a,
        paired=normal(7, 20, 3),
        slip_prior=normal(7, 20),
        tilt_prior=normal(7, 20),
        history=normal(20, 9),
        camera=normal(4, 15, 24, 3) * 50 + 140,
        terrain=normal(3, 12, 13),
        timeline=normal(7, 20, 2, 50),
        risk=np.full((n, 7), 0.05),
    )
    x = table.control(sample)
    x["frozen"] = torch.from_numpy(normal(3, 1024))
    return x


def labels(n):
    torch.manual_seed(15)
    return dict(
        physical=torch.randn(n, 7, 4, 5) * 0.1,
        contact=torch.rand(n, 7) < 0.1,
        views=torch.randint(255, (n, 7, 4, 15, 24, 3), dtype=torch.uint8),
        readings=torch.randn(n, 7, 4, 7) * 0.25,
    )


@pytest.mark.parametrize(
    "name", ("sadl", "hybrid", "frozen", "student", "pooled", "absolute")
)
def test_permuting_plans_only_reorders_predictions(name):
    x = data()
    g = fit.goals("cpu")
    order = [6, 0, 2, 5, 1, 4, 3]
    net = network.World(fit.VARIANTS[name]).eval()
    p = net(x, g)
    shifted = {
        k: (v[:, order] if k in ("plans", "sampled", "prior", "logit") else v)
        for k, v in x.items()
    }
    q = net(shifted, g)
    for k in ("physical", "logit", "latent"):
        torch.testing.assert_close(q[k], p[k][:, order])
    for k in ("direct", "cost"):
        torch.testing.assert_close(q[k], p[k][:, :, order])
    if name == "pooled":
        for key in ("physical", "logit", "latent"):
            torch.testing.assert_close(p[key], p[key][:, :1].expand_as(p[key]))


def test_individual_candidate_change_cannot_rewrite_other_predictions():
    inputs = data()
    m = network.World()
    original = m(inputs, fit.goals("cpu"))
    inputs["plans"][:, 0, 0, 1] += 0.1
    changed = m(inputs, fit.goals("cpu"))
    for key in ("physical", "logit", "latent"):
        torch.testing.assert_close(
            changed[key][:, 1:], original[key][:, 1:], atol=0, rtol=0
        )
        assert not torch.equal(changed[key][:, 0], original[key][:, 0])


def test_no_target_enters_the_inference_table_or_direct_actor():
    x = data(2)
    z = labels(2)
    net = network.World()
    g = fit.goals("cpu")
    p = net(x, g)
    q = net({**x, **z}, g)
    for k in p:
        assert torch.equal(p[k], q[k])
    x["prior"].zero_()
    x["logit"].fill_(10.0)
    x["sampled"].fill_(1.0)
    assert torch.equal(net(x, g)["direct"], p["direct"])


def test_inference_does_not_change_with_batch_neighbors():
    x = data()
    net = network.World()
    full = net(x, fit.goals("cpu"))
    single = net({k: v[:1] for k, v in x.items()}, fit.goals("cpu"))
    for k in full:
        torch.testing.assert_close(single[k], full[k][:1])


def test_forecast_is_independent_of_goal_but_policies_can_respond():
    net = network.World()
    x = data(3)
    a = net(x, fit.goals("cpu"))
    b = net(x, fit.goals("cpu").flip(0))
    for key in ("logit", "latent", "physical"):
        assert torch.equal(a[key], b[key])
    for key in ("direct", "cost"):
        torch.testing.assert_close(a[key], b[key].flip(1))
        assert not torch.equal(a[key], b[key])


def test_teacher_is_detached_and_uses_only_explicit_averaging():
    net = network.World()
    teacher = copy.deepcopy(net.sense)
    x = data(5)
    y = labels(5)
    g = fit.goals("cpu")
    initial = next(teacher.parameters()).detach().clone()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.05)
    result = net(x, g)
    loss, _ = objectives.terms(net, result, y, teacher, g, 0)
    loss.backward()
    optimizer.step()
    assert all(p.grad is None for p in teacher.parameters())
    assert torch.equal(next(teacher.parameters()), initial)
    network.update_teacher(teacher, net.sense, tau=0.8)
    torch.testing.assert_close(
        next(teacher.parameters()), 0.8 * initial + 0.2 * next(net.sense.parameters())
    )


def test_sadl_proxies_match_independent_eigenvalue_and_cca_computation():
    rng = np.random.default_rng(85)
    x, y = rng.normal(size=(94, 9)), rng.normal(size=(94, 6))
    x = x + 12
    y += x[:, :6]

    def whiten(a):
        b = a - a.mean(0)
        values, vectors = np.linalg.eigh(b.T @ b / len(b))
        return b @ vectors / np.sqrt(values + capacity.RIDGE * values.mean())

    c = whiten(x).T @ whiten(y) / len(x)
    s = np.linalg.svd(c, compute_uv=False)
    expected = np.log1p(capacity.SNR * s**2).mean() / np.log1p(capacity.SNR)
    h, z = torch.from_numpy(x), torch.from_numpy(y)
    assert float(capacity.transmission(h, z)) == pytest.approx(expected, abs=1e-10)
    ev = np.linalg.eigvalsh(np.cov(x, rowvar=False, bias=True)) / np.mean(x * x)
    excitation = np.log1p(capacity.SNR * ev).mean() / np.log1p(capacity.SNR)
    assert float(capacity.excitation(h)) == pytest.approx(excitation, abs=1e-10)
    assert capacity.excitation(h - h.mean(0)) > capacity.excitation(h)


def test_supply_penalty_gradient_stays_on_encoder_and_switches_off():
    torch.manual_seed(81)
    h = (torch.randn(128, 8) * 0.03 + 1).requires_grad_()
    z = torch.randn(128, 8, requires_grad=True)
    loss, request, available = capacity.shortage(
        h, z, torch.tensor(0.1), torch.tensor(1.0)
    )
    assert request > available and loss > 0
    loss.backward()
    assert z.grad is None
    assert h.grad is not None and torch.isfinite(h.grad).all() and h.grad.norm() > 0
    inactive = capacity.shortage(h, z, torch.tensor(1.0), torch.tensor(1.0))[0]
    assert float(inactive.detach()) == 0.0


@pytest.mark.parametrize("kind", ("sadl", "variance", "none", "sig"))
def test_finite_with_identical_or_zero_vectors(kind):
    x = torch.ones(8, 32, requires_grad=True)
    z = torch.zeros(8, 24, requires_grad=True)
    loss = capacity.regularize(x, z, kind)
    assert torch.isfinite(loss)
    if loss.requires_grad:
        loss.backward()
        for a in x, z:
            if a.grad is not None:
                assert torch.isfinite(a.grad).all()
    assert capacity.description(x)["rank"] == 0
    assert capacity.description(z)["rank"] == 0


def test_demand_collapse_reference_and_orthogonal_invariance():
    torch.manual_seed(145)
    z = torch.randn(32, 16)
    directions = torch.randn(16, 64)
    q = torch.linalg.qr(torch.randn(16, 16)).Q
    a, b = capacity.normal_sketch(torch.zeros_like(z), directions)
    torch.testing.assert_close(a, b)
    left = capacity.normal_sketch(z, directions)[0]
    right = capacity.normal_sketch(z @ q, q.T @ directions)[0]
    torch.testing.assert_close(left, right)
    torch.testing.assert_close(capacity.excitation(z), capacity.excitation(-3 * z @ q))


def test_fit_replay_and_bad_split_and_digest(tmp_path):
    x = data(8)
    del x["frozen"]
    d = table.Table(x, labels(8), dict(source="a", observations="b"), "fit", "clean")
    b = replace(d, hashes=dict(source="c", observations="d"), part="dev")
    with pytest.raises(ValueError):
        fit.fit(d, d, tmp_path, "sadl")
    with pytest.raises(ValueError):
        fit.fit(d, replace(b, hashes=d.hashes), tmp_path, "sadl")
    first = fit.fit(d, b, tmp_path, "sadl", epochs=2, batch=4)
    second = fit.fit(d, b, tmp_path, "sadl", epochs=2, batch=4, verify=True)
    assert first == second
    with pytest.raises(ValueError):
        fit.load(tmp_path, "sadl", expected="wrong")
    curve = tmp_path / "sadl/curve.json"
    curve.write_bytes(curve.read_bytes() + b" ")
    with pytest.raises(ValueError):
        fit.load(tmp_path, "sadl")
