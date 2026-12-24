import json

import numpy as np
import pytest

from . import features as f, predict as p


def test_convolution_orientation_and_dilation():
    x = np.arange(2 * 5 * 8 * 3, dtype="f4").reshape(2, 5, 8, 3)
    kernels = np.zeros((5, 3, 3, 3), "f4")
    kernels[0, 1, 2, 0] = 1
    kernels[1, 2, 0, 2] = 2
    kernels[3, 0, 1, 1] = -3
    actual = p.conv(x, kernels, np.arange(5, dtype="f4"), 2)
    np.testing.assert_array_equal(actual[:, :-2, 2:, 0], x[:, 2:, :-2, 1])
    np.testing.assert_array_equal(actual[:, 2:, :-2, 1], 2 * x[:, :-2, 2:, 2] + 1)
    np.testing.assert_array_equal(actual[..., 3], 3 - 3 * x[..., 0])
    assert (actual[:, -2:, :, 0] == 0).all() and (actual[:, :2, :, 1] == 1).all()


def test_decoded_masks_retain_global_abstention():
    x = np.ones((2, 2, *f.PLAN), "f4")
    ready = np.array([False, True])
    m = p.decode(x, ready, 50)
    assert not m.risk[0].any() and not m.height[0].any() and not m.raised[0].any()
    assert m.raised[1].all()
    np.testing.assert_allclose(m.height[1], 0.10)
    with pytest.raises(ValueError):
        p.decode(x, ready, 1)
    with pytest.raises(ValueError):
        p.decode(x, ready.astype(int), 50)
    vals = {k: np.zeros(s, "f4") for k, s in p.layout("local").items()}
    p.validate("local", vals)
    vals["head.bias"][0] = np.nan
    with pytest.raises(ValueError):
        p.validate("local", vals)
    with pytest.raises(ValueError):
        p.raw("local", vals, np.full((1, *f.SHAPE), np.inf, "f4"))


@pytest.mark.parametrize("kind", p.ARCH)
def test_layer_stack_matches_reference(kind):
    torch = pytest.importorskip("torch")
    from . import learn, train

    torch.set_num_threads(1)
    torch.manual_seed(418)
    net = learn.Network(kind)
    x = np.random.default_rng(27).normal(0, 0.44, (3, *f.SHAPE)).astype("f2")
    y = net(torch.from_numpy(x.astype("f4")))
    pred = p.raw(kind, train.parameters(net), x)
    np.testing.assert_allclose(y.detach().numpy(), pred, atol=2e-6)
    truth = torch.rand_like(y[:, 0]) * 0.17
    loss = learn.objective(y, truth)
    loss.backward()
    assert all(torch.isfinite(z.grad).all() for z in net.parameters())


def test_small_training_replay_and_integrity(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("mujoco")
    from . import train, dataset, corpus, world

    source = tmp_path / "observations"
    cache = tmp_path / "cache"
    out = tmp_path / "model"
    for name in ("fit", "dev"):
        corpus.build(source, corpus.recipe(398, name, 5, 3))
        dataset.build(source, name, cache)
    settings = dict(epochs=2, batch_size=3, seed=713)
    code = train.run(cache, out, "local", **settings)
    assert code == train.run(cache, out, "local", verify=True, **settings)
    model = p.Model.load(out)
    d = dataset.read(cache, "dev")
    direct = model.predict(f.project(world.render(398, "dev", 2)[0]))
    batched = model.batch(d.features, d.observed)
    np.testing.assert_allclose(batched.risk[2], direct.risk, atol=1e-6)
    np.testing.assert_allclose(batched.height[2], direct.height, atol=1e-6)
    fp = out / "model.json"
    info = json.loads(fp.read_bytes())
    info["threshold"] = 1
    from rover_replay.records import canonical

    fp.write_bytes(canonical(info) + b"\n")
    with pytest.raises(ValueError):
        p.Model.load(out)
