"""Censoring boundaries, side symmetry and equality to one proposal at a time."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from terrain_forecast.sensor import SHAPE
from ..test_forecast import data as history
from .. import corpus
from . import data, predictor as p, surface, train

torch.set_num_threads(1)


def inputs(n=4):
    x = history(n)
    torch.manual_seed(7801)
    x["surface"] = torch.rand(n, *surface.DIM)
    return {k: x[k] for k in p.XKEYS}


def test_interior_boundaries_terminal_contact_and_censoring():
    stamps = torch.tensor([[0, 498, 500, 1000, 1500, 1998, 2000, 65535]])
    first = p.bins(stamps)
    assert first.tolist() == [[0, 0, 1, 2, 3, 3, 3, 4]]
    assert p.scored_component("split", first)[0, -2].tolist() == [0, 0, 0, 1]
    assert p.scored_component("split", first)[0, 3].tolist() == [0, 0, 1, 1]
    assert p.scored_component("untimed", first)[0, 3].tolist() == [1, 1, 1, 1]
    assert not p.scored_component("single", first).any()
    for k in p.METHODS:
        assert not p.scored_component(k, first)[0, -1].any()
    for x in (
        stamps.float(),
        stamps[0],
        torch.tensor([[1999]]),
        torch.tensor([[2002]]),
        torch.tensor([[-2]]),
    ):
        with pytest.raises(ValueError):
            p.bins(x)


@pytest.mark.parametrize("kind", p.METHODS)
def test_mirror_changes_signs_and_preserves_symmetric_channels(kind):
    x = inputs()
    predictor = p.Dynamics(kind)
    sign = torch.tensor([1.0, -1.0, -1.0, 1.0, 1.0])
    reflected = dict(
        x,
        past=p.reflect_history(x["past"]),
        prior=x["prior"] * sign,
        sampled=x["sampled"].flip(3),
        surface=x["surface"].flip(3),
    )
    a, b = predictor(x), predictor(reflected)
    for k in a:
        expected = a[k] * sign if k in ("paths", "physical") else a[k]
        torch.testing.assert_close(b[k], expected, rtol=1e-6, atol=2e-7)
    torch.testing.assert_close(a["events"].sum(-1), torch.ones_like(a["logit"]))
    assert (a["weights"] >= 0).all() and (a["scales"] >= 0.0015).all()
    assert (a["weights"][..., 1].diff(dim=2) >= 0).all()
    if kind == "single":
        torch.testing.assert_close(a["paths"][..., 0, :], a["physical"])
    elif kind == "untimed":
        assert not a["weights"].diff(dim=2).any()
    else:
        torch.testing.assert_close(
            a["events"][..., :-1].cumsum(-1), a["weights"][..., 1]
        )
    with pytest.raises(ValueError):
        predictor(dict(x, first=torch.zeros(4, 7)))


def test_reordering_and_subsetting_siblings():
    x = inputs()
    m = p.Dynamics("split")
    a = m(x)
    for ids in ([2, 1, 6, 4, 0, 3, 5], [5]):
        b = m({k: (v if k == "past" else v[:, ids]) for k, v in x.items()})
        for k in a:
            torch.testing.assert_close(b[k], a[k][:, ids], rtol=1e-5, atol=2e-7)
    m = p.Dynamics("strips")
    before = m(x)
    after = m(dict(x, surface=x["surface"] + 100))
    for k in before:
        torch.testing.assert_close(before[k], after[k], rtol=0, atol=0)


@pytest.mark.parametrize("event", [0, 3, 4])
def test_batches_without_contrasting_pairs_have_finite_losses(event):
    x = inputs()
    m = p.Dynamics("split")
    y = dict(first=torch.full((4, 7), event), physical=x["prior"] - 0.01)
    loss, parts = p.criterion(m, m(x), y)
    assert parts["pair"].item() == 0
    if event == 4:
        assert parts["timing"].item() == 0
    loss.backward()
    assert loss.isfinite() and all(
        t.grad is not None and t.grad.isfinite().all() for t in m.parameters()
    )


def test_frozen_surface_identity_and_blank_frames():
    model = surface.reader()
    d = np.zeros((1, *SHAPE), "u2")
    pose = np.ones((1, 7, 20, 3), "f")
    result = surface.query(model, d, pose)
    assert result.shape == (1, *surface.DIM) and not result.any()
    with pytest.raises(ValueError):
        surface.query(replace(model, identity="other"), d, pose)
    with pytest.raises(ValueError):
        data.load(None, "test", pilot=True)
    with pytest.raises(ValueError):
        surface.collect(None, "dev", "no_wheels")


def test_decoded_weights_and_fixed_units():
    net = p.Dynamics("untimed")
    x = inputs()
    b = train.decode(train.encode(net), "untimed")
    torch.testing.assert_close(net(x), b(x), atol=0, rtol=0)
    values = {k: v.numpy() for k, v in net.state_dict().items()}
    for bad in (
        dict(values, spread=values["spread"] * 1.01),
        dict(values, sign=values["sign"].astype(float)),
        dict(values, extra=np.zeros(1)),
    ):
        with pytest.raises(ValueError):
            train.decode(corpus.encode(bad), "untimed")
