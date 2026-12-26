"""Check provenance, sensor boundaries, repeatability and action dependence."""

from copy import deepcopy
from dataclasses import replace
import numpy as np
import pytest
import torch

from . import train as t, network as n, mechanics as m
from .test_motion import data


@pytest.fixture(scope="module")
def example():
    t.setup(t.SEEDS[0])
    a = data()
    return a, t.anchors(a)


def test_rate_integration_agrees_across_angle_wrap():
    x = torch.linspace(-3, 3, 2 * 20 * 3, dtype=torch.float64).reshape(2, 20, 3)
    np.testing.assert_allclose(n.integrate(x), m.integrate(x.numpy()), atol=1e-12)


def test_complete_balanced_batches_independent_of_model_draws():
    for count in (2, 13, 192, 193, 384, 385):
        a = t.schedule(count)
        torch.randn(42)
        b = t.schedule(count)
        assert len(a) == len(b)
        for j, k in zip(a, b, strict=True):
            assert torch.equal(j, k) and len(j) >= 2
        assert torch.equal(torch.cat(a).sort().values, torch.arange(count))
    with pytest.raises(ValueError, match="invalid batch"):
        t.schedule(1)


def test_no_response_or_odometry_leaks_into_ablations(example):
    a, fitted = example
    _, plant, bank = t.readers(fitted)
    q = a.request
    x = n.encode(q, plant, bank, n.DESIGNS["inertial"])
    y = n.encode(q.intervene("odometry"), plant, bank, n.DESIGNS["inertial"])
    assert all(torch.equal(x[k], w) for k, w in y.items())
    assert not torch.any(x["sensors"][:, :, :3])
    direct = n.encode(q, plant, bank, n.DESIGNS["direct"])
    assert not torch.any(direct["proposals"][:, :, 6:])
    with pytest.raises(ValueError, match="disabled observation"):
        n.Predictor(n.DESIGNS["direct"])(**x)
    with pytest.raises(ValueError, match="disabled observation"):
        n.Predictor(n.DESIGNS["inertial"])(**direct)


@pytest.mark.parametrize("kind", tuple(n.DESIGNS))
def test_command_prefix_and_gradient_paths(example, kind):
    a, fitted = example
    _, plant, bank = t.readers(fitted)
    design = n.DESIGNS[kind]
    model = n.Predictor(design)
    target = deepcopy(model.encoder)
    packed = n.encode(a.request, plant, bank, design)
    assert set(packed) == {"commands", "sensors", "proposals"}
    result = model(**packed)
    for i in (1, 4, 11, 19):
        partial = model(**n.encode(a.request.prefix(i), plant, bank, design))
        torch.testing.assert_close(partial["pose"], result["pose"][:, :i])
    held = model(**n.encode(a.request.intervene("shift"), plant, bank, design))
    assert not torch.allclose(held["pose"], result["pose"])
    losses = n.objective(
        result, n.tensor(a.trajectory), n.tensor(a.future), design, target, 4
    )
    assert ("future" in losses) == design.latent
    sum(losses.values()).backward()
    assert all(p.grad is None for p in target.parameters())
    assert (
        model.encoder.body[0].weight.grad.norm() > 0
        and model.gru.weight_ih_l0.grad.norm() > 0
    )
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )


def test_optimization_and_serialization_round_trip(example):
    a, fitted = example
    b = replace(a, split="dev")
    cfg = ("sadl", t.SEEDS[0], 2)
    model, history = t.fit(a, b, fitted, *cfg)
    copy, again = t.fit(a, b, fitted, *cfg)
    raw = t.numeric(t.arrays(model))
    assert history == again and raw == t.numeric(t.arrays(copy))
    assert raw == t.numeric(t.arrays(t.restore(raw, "sadl")))
    with pytest.raises(ValueError, match="physical scale"):
        t.restore(raw, "direct")
    with pytest.raises(ValueError, match="registered"):
        t.fit(a, replace(b, split="grass"), fitted, *cfg)
    with pytest.raises(ValueError, match="model tensor"):
        t.restore(t.numeric(dict(t.arrays(model), scale=np.ones(1))), "sadl")
