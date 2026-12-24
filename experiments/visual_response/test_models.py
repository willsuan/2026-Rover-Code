"""Every action branch starts from the same history."""

from __future__ import annotations

import numpy as np
import pytest

from . import features as F, predict as P, window as W, samples as T
from .test_response import example


def model(kind):
    rng = np.random.default_rng(67)
    return P.Model(
        kind,
        {
            k: rng.normal(0, 0.06, shape).astype("f4")
            for k, shape in P.schema(kind).items()
        },
    )


def test_causal_filters_no_later_demand():
    h, plan = example()
    c = F.condition(h)
    y = c.offer(plan)
    flip = F.condition(h.reflect())
    np.testing.assert_array_equal(c.history, F.mirror_history(flip.history))
    np.testing.assert_array_equal(c.stats, F.reflect_stats(flip.stats))
    np.testing.assert_array_equal(
        y.basis, F.mirror_plan(flip.offer(plan[..., ::-1]).basis)
    )
    alt = plan.copy()
    alt[:, 5:] = 1.0
    x = c.offer(alt)
    for k, a in vars(y).items():
        np.testing.assert_array_equal(a[:, :5], getattr(x, k)[:, :5])


@pytest.mark.parametrize("kind", F.KINDS)
def test_shared_history_and_order(kind):
    h, u = example()
    net = model(kind)
    state = net.condition(h)
    whole = state.predict(u)
    for k in (1, 2, 4, 9, 15, 20, 29):
        earlier = state.predict(u[:, :k])
        np.testing.assert_allclose(
            whole.twist[:, :k], earlier.twist, rtol=1.0e-6, atol=2.0e-7
        )
    mirrored = net.condition(h.reflect()).predict(u[..., ::-1])
    np.testing.assert_allclose(
        mirrored.path, whole.path * F.SIGN, rtol=1.0e-6, atol=1.0e-7
    )
    multiple = net.condition(h.take(slice(1)))
    proposals = multiple.predict(u).path
    np.testing.assert_allclose(proposals[0], whole.path[0], atol=2.0e-7)
    np.testing.assert_allclose(
        proposals[-1], multiple.predict(u[-1:]).path[0], atol=2.0e-7
    )
    z = W.History(h.actions * 0, h.motion * 0)
    assert not net.condition(z).predict(u * 0).path.any()


@pytest.mark.parametrize("name", F.KINDS)
def test_torch_forward_backward_and_numpy(name):
    torch = pytest.importorskip("torch")
    from . import network as N

    torch.set_num_threads(1)
    h, u = example()
    data = dict(
        request=np.concatenate((h.actions, u), axis=1),
        camera=h.motion[..., :2],
        gyro=h.motion[..., 2],
        path=np.zeros((len(u), 30, 3), np.float32),
    )
    d = T.Examples(data, {}, {}, "toy", "local")
    batch = N.Batch.build(d, "cpu")
    learner = N.Predictor(name)
    reader = P.Model(name, learner.arrays())
    y = learner(batch)
    our = reader.condition(h).predict(u)
    np.testing.assert_allclose(y.detach().numpy(), our.twist, rtol=1.0e-5, atol=1.0e-6)
    loss = batch.objective(learner)
    loss.backward()
    assert all(
        t.grad is not None and torch.isfinite(t.grad).all()
        for t in learner.parameters()
    )


def test_mixed_observers_and_changed_draws():
    template = T.Examples(
        dict(request=np.zeros((1, 50, 2))), {}, {}, "visual", "corrected"
    )
    from dataclasses import replace
    from .record import HELD

    g = {k: replace(template, matches={k: "one"}) for k in HELD}
    T.matched(g)
    for change in (
        dict(selection="two"),
        dict(matches={"lag": "two"}),
        dict(data=dict(request=np.ones((1, 50, 2)))),
    ):
        with pytest.raises(ValueError):
            T.matched(dict(g, lag=replace(g["lag"], **change)))
