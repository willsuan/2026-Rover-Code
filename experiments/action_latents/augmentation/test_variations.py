from dataclasses import replace

import pytest
import torch

from .. import table
from ..test_forecast import data, labels
from ..imagine import joint, learn, sample
from ..imagine.test_generator import sample as camera
from . import optimize, variations as v


def fixture(n=5):
    x = data(n)
    del x["frozen"]
    y = dict(labels(n), stamp=torch.arange(n * 7).reshape(n, 7))
    rows = table.Table(x, y, {"source": "sim"}, "fit", "clean")
    banks = {
        k: torch.randint(256, (n, d, *v.CLIP), dtype=torch.uint8)
        for k, d in v.SIZES.items()
    }
    return rows, banks


def same(x, y):
    assert set(x) == set(y)
    for k, t in x.items():
        assert torch.equal(t, y[k]), k


def test_mirror_axes_and_involution():
    t, _ = fixture()
    x, y = t.inputs, t.targets
    a, b = v.mirror_x(x), v.mirror_y(y)
    assert torch.equal(a["camera"][:, :, 0, 0], x["camera"][:, :, 0, -1])
    assert torch.equal(a["terrain"][:, :, 0], x["terrain"][:, :, -1])
    assert torch.equal(a["plans"][..., 0], x["plans"][..., 1])
    assert torch.equal(a["sampled"][:, :, :, 0], x["sampled"][:, :, :, 1])
    assert torch.equal(a["prior"][..., 2], -x["prior"][..., 2])
    assert torch.equal(a["past"][..., 2], -x["past"][..., 2])
    assert torch.equal(a["history"][..., 3:6], x["history"][..., 6:9])
    assert torch.equal(b["readings"][..., 3:6], y["readings"][..., :3])
    assert torch.equal(b["readings"][..., 6], -y["readings"][..., 6])
    assert torch.equal(b["physical"][..., 1], -y["physical"][..., 1])
    assert torch.equal(b["physical"][..., 3:], y["physical"][..., 3:])
    assert torch.equal(b["stamp"], y["stamp"])
    same(x, v.mirror_x(a))
    same(y, v.mirror_y(b))
    with pytest.raises(ValueError):
        v.mirror_x(dict(x, truth=y["physical"]))


@pytest.mark.parametrize("method", v.METHODS)
def test_paired_batches_independent_of_visitation_order(method):
    t, banks = fixture()
    p = v.FitTable.create(t, banks, method, 2, 17)
    q = v.FitTable.create(t, banks, "mirror", 2, 17)
    orig = [{k: d.clone() for k, d in z.items()} for z in (t.inputs, t.targets)]
    whole = torch.arange(len(t))
    with pytest.raises(ValueError):
        p.finish()
    for epoch in range(2):
        x, y = p.batch(whole)
        other, control = q.batch(whole.flip(0))
        same(x, {k: d.flip(0) for k, d in other.items()})
        raw = y.pop("views")
        clean = control.pop("views").flip(0)
        same(y, {k: d.flip(0) for k, d in control.items()})
        for i, (flip, switch, draw) in enumerate(p.schedule[epoch].tolist()):
            if not switch or method == "mirror":
                assert torch.equal(raw[i], clean[i])
                continue
            key = "flow" if method == "shifted" else method
            expected = banks[key][i, draw % v.SIZES[key]]
            if method == "shifted":
                expected = expected.roll(3, 0)
            if flip:
                expected = expected.flip(-2)
            assert torch.equal(expected, raw[i])
    same(t.inputs, orig[0])
    same(t.targets, orig[1])
    assert p.finish() == q.finish()
    with pytest.raises(ValueError):
        p.batch(whole)


def test_reject_wrong_population_transforms_and_indices():
    t, banks = fixture()
    for bad in [
        replace(t, part="dev"),
        replace(t, part="test"),
        replace(t, fault="masked"),
    ]:
        with pytest.raises(ValueError):
            v.FitTable.create(bad, banks, "flow", 2, 17)
        with pytest.raises(ValueError):
            v.prepare(None, bad, None, None)
    with pytest.raises(ValueError):
        v.FitTable.create(t, dict(banks, flow=banks["mean"]), "flow", 2, 17)
    p = v.FitTable.create(t, banks, "flow", 2, 17)
    for x in [
        torch.tensor([1, 1]),
        slice(0, 3),
        torch.tensor([0, -1]),
        torch.tensor([5]),
    ]:
        with pytest.raises(ValueError):
            p.batch(x)
    assert not p.visits.any()


def test_generated_variants_commute_with_reordering():
    learn.setup()
    base = learn.System().eval()
    model = joint.Joint(base).eval()
    # Identity covariance keeps the test independent of any fitted archive.
    model.coherent.fill_diagonal_(1)
    model.scaled.fill_diagonal_(1)
    d = camera(2)
    noise = sample.shared(0, 2)
    order = [1, 5, 6, 2, 3, 0, 4]
    a = v.render(d, base, model, noise)
    inputs = {k: t[:, order] if k in sample.ACTION else t for k, t in d.items()}
    b = v.render(inputs, base, model, noise)
    for k in ("flow", "joint", "mean"):
        assert a[k].shape == (v.SIZES[k], 2, *v.CLIP)
        torch.testing.assert_close(a[k][:, :, order], b[k], rtol=0, atol=0.001)


def test_locks_and_seeds(tmp_path):
    assert set(optimize.references()) == {"sadl", "second", "third"}
    with pytest.raises(ValueError, match="locked generator"):
        optimize.run(None, None, None, tmp_path, "a" * 64)
