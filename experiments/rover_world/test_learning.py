import json

import numpy as np
import pytest

from .context import Context
from .dataset import Query
from .predict import Model, rollout
from .test_kinematics import fixture


@pytest.fixture(scope="module")
def tiny():
    torch = pytest.importorskip("torch")
    from .learning import Dynamics

    torch.manual_seed(207)
    d = fixture(60)
    name = "husky_tile"
    c = Context.fit(d)
    c = Context(name, c.nominal, c.bounded, c.speed, c.turn)
    x = c.prepare(d.query)
    network = Dynamics(x.features.shape[-1], 16)
    net = {k: v.detach().cpu().numpy().copy() for k, v in network.state_dict().items()}
    return d, c, network, net


def test_cpu_reference_and_loss_gradient(tiny):
    import torch
    from .learning import examples, objective

    d, c, network, weights = tiny
    batch = examples({c.name: c}, {c.name: d}, mirror=False, device="cpu")
    with torch.inference_mode():
        ref = [v.numpy() for v in network(*batch[:5])]
    for actual, expected in zip(rollout(weights, c.prepare(d.query)), ref, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=2e-6)
    value = objective(network, batch, path_weight=0.2, wheel_weight=0.35)
    value.backward()
    assert all(torch.isfinite(p.grad).all() for p in network.parameters())


def test_future_plan_and_targets_cannot_leak(tiny):
    d, c, _, weights = tiny
    q = Query(d.query.commands.copy(), d.query.initial.copy())
    a = c.prepare(q)
    q.commands[:, 14:] *= -1
    b = c.prepare(q)
    old = rollout(weights, a)[0]
    new = rollout(weights, b)[0]
    assert np.array_equal(a.features[:, :14], b.features[:, :14])
    assert np.array_equal(old[:, :14], new[:, :14])
    assert not np.allclose(old[:, -1], new[:, -1])
    q.commands[:] = 0
    q.initial[:] = 0
    assert not rollout(weights, c.prepare(q))[0].any()


def test_stable_export_roundtrip(tmp_path, tiny):
    from .train import describe

    d, c, _, weights = tiny
    from .dataset import SOURCES, sha256

    out = tmp_path / "weights.npz"
    np.savez(out, **weights)
    cfg = dict(
        scope="offline",
        format="rover-motion-gru-1",
        recipe=dict(width=16),
        sources={c.name: SOURCES[c.name][1]},
        context={c.name: describe(c)},
        sha256=sha256(out.read_bytes()),
    )
    path = tmp_path / "model.json"
    path.write_text(json.dumps(cfg))
    m = Model.load(tmp_path)
    assert np.array_equal(
        m.predict(c.name, d.query), rollout(weights, c.prepare(d.query))[0]
    )
    raw = out.read_bytes()
    out.write_bytes(raw[:-3] + b"bad")
    with pytest.raises(ValueError, match="weights"):
        Model.load(tmp_path)
    np.savez(out, **{**weights, "initial.bias": np.empty(1)})
    cfg["sha256"] = sha256(out.read_bytes())
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="parameter"):
        Model.load(tmp_path)
