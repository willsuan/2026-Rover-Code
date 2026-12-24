from __future__ import annotations
import numpy as np
import pytest

from rover_replay.records import canonical, digest
from . import dataset, predict


def synthetic(n, seed):
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, predict.DIM)).astype(np.float32)
    x[:, 3] = r.uniform(30, 220, n)
    x[:, 0] = r.uniform(3, 65, n)
    x[:, 5:7] *= 12
    labels = (
        x[:, 3:4]
        + r.normal(size=(n, 1))
        + x[:, 4:5] * 4
        + dataset.OFFSETS[None, :] * x[:, 1:2]
    )
    return dict(inputs=x, targets=labels.astype(np.float32))


def test_conventional_comparators_have_no_label_argument():
    x = synthetic(50, 5)["inputs"]
    a = predict.conventional(x, 0)
    b = predict.conventional(x, np.clip(x[:, 1], -1, 1), smooth=0.25)
    np.testing.assert_array_equal(a.mean, x[:, 3])
    assert a.delta.shape == b.delta.shape == (50,)
    assert np.max(abs(a.mean - b.mean)) > 1
    with pytest.raises(ValueError):
        predict.conventional(x, 2)


def train_tiny(kind):
    torch = pytest.importorskip("torch")
    from . import learn, train

    torch.set_num_threads(1)
    fit, dev = synthetic(420, 711), synthetic(125, 13)
    cfg = train.recipe(kind, 12, 2, 871)
    params, scores = learn.fit(cfg, fit, dev)
    score = learn.evaluate(kind, params, dev)
    assert min(s["nll"] for s in scores) == pytest.approx(score["nll"], abs=1e-5)
    return params, dev["inputs"], cfg


@pytest.mark.parametrize("kind", predict.KINDS)
def test_small_fit_and_portable_inference(kind):
    w, x, meta = train_tiny(kind)
    observed = predict.predict(kind, w, x)
    observed.check(125)
    if kind == "linear":
        assert abs(observed.mean - (x[:, 3] + 4 * x[:, 4])).mean() < 0.5
        return
    import torch
    from .learn import Camera

    m = Camera(kind, meta["width"], w)
    m.load_state_dict({k: torch.from_numpy(v) for k, v in w.items()})
    with torch.no_grad():
        tensors = m(torch.from_numpy(x))
    for y, z in zip(
        (observed.delta, observed.mean, observed.scale), tensors, strict=True
    ):
        np.testing.assert_allclose(y, z.numpy(), atol=2e-5, rtol=2e-6)
    if kind == "appearance":
        assert (observed.delta == 0).all()
    other = x.copy()
    other[:, predict.S :] *= -2
    second = predict.predict(kind, w, other)
    np.testing.assert_array_equal(second.delta, observed.delta)
    if kind == "static":
        np.testing.assert_array_equal(second.mean, observed.mean)
        np.testing.assert_array_equal(second.scale, observed.scale)
    else:
        assert not np.array_equal(second.mean, observed.mean)


def test_supervision_interpolates_endpoints_and_propagates_gradients():
    torch = pytest.importorskip("torch")
    from .learn import interpolate

    d = torch.tensor([-1, -0.36, 0.0, 0.4, 1.0], requires_grad=True)
    y = torch.from_numpy(12 + 25 * dataset.OFFSETS).expand(5, -1)
    pred = interpolate(y, d)
    torch.testing.assert_close(pred, 12 + 25 * d)
    pred.sum().backward()
    torch.testing.assert_close(d.grad, torch.full_like(d, 25.0))


def test_export_integrity_and_shape(tmp_path):
    w, x, recipe = train_tiny("full")
    history = canonical([dict(epoch=1)])
    inputs = {"fit": "1" * 64, "dev": "2" * 64}

    def put():
        raw = dataset.pack(**w)
        row = dict(
            version=1,
            recipe=recipe,
            history=digest(history),
            inputs=inputs,
            sha256=digest(raw),
        )
        (tmp_path / "parameters.npz").write_bytes(raw)
        (tmp_path / "model.json").write_bytes(canonical(row))
        (tmp_path / "epochs.json").write_bytes(history)

    put()
    model = predict.Model.load(tmp_path, expected=inputs)
    assert not model.weights["center"].flags.writeable
    expected = predict.predict("full", w, x).mean
    np.testing.assert_array_equal(model.predict(x).mean, expected)
    with pytest.raises(ValueError):
        predict.Model.load(tmp_path, expected=dict(inputs, fit="0" * 64))
    with pytest.raises(ValueError):
        model.predict(x[:, :-1])
    x[0, 1] = np.inf
    with pytest.raises(ValueError):
        model.predict(x)
    (tmp_path / "parameters.npz").write_bytes(b"")
    with pytest.raises(ValueError):
        predict.Model.load(tmp_path)
    w["center"] = w["center"][:-1]
    put()
    with pytest.raises(ValueError, match="weights"):
        predict.Model.load(tmp_path)
