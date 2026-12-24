"""Training parity, denied sensors, temporal isolation and calibration boundaries."""

from dataclasses import replace

import cv2
import numpy as np
import pytest
from visual_motion import scene as S
from . import evaluate as D, inputs as I, model as M, generate as G, online as O


@pytest.fixture(scope="module")
def sample():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    c = G.draw(G.PILOT, "bands", 2)
    row, x = G.collect(c)
    return c, {
        k: v[None] if k != "raw" else v[:, [0, 1, 8]][None]
        for k, v in x.items()
        if k != "truth"
    }


def model(mode):
    r = np.random.default_rng(7721)
    return M.Model(
        mode,
        {k: r.normal(0.0, 0.08, s).astype("f4") for k, s in M.shapes(mode).items()},
    )


def test_no_unobserved_channels(sample):
    _, x = sample
    mono = I.prepare(x, "mono")
    y = {**x, "images": None, "quality": None}
    z = I.prepare(y, "mono")
    assert np.array_equal(mono.features, z.features)
    assert np.array_equal(mono.choices, z.choices)
    with pytest.raises(ValueError):
        I.prepare({**x, "raw": np.zeros((1, 50, 9), "f4")}, "mono")


@pytest.mark.parametrize("mode", I.MODES)
def test_no_future_and_exact_right_mask(sample, mode):
    _, x = sample
    b = I.prepare(x, mode)
    net = model(mode)
    y = net(b)
    n = 17
    z = net(b.take(time=slice(None, n)))
    assert np.allclose(y.velocity[:, :n], z.velocity, rtol=0, atol=1e-6)
    assert not y.weights[~b.mask].any()
    assert np.max(abs(y.weights.sum(2) - 1)) < 1e-6
    missing = I.prepare(
        {k: v if k == "raw" else np.zeros_like(v) for k, v in x.items()}, mode
    )
    fallback = net(missing)
    assert np.array_equal(fallback.velocity, missing.choices[:, :, 0])
    assert np.array_equal(fallback.scale, missing.scale)
    assert np.array_equal(fallback.weights[..., 0, :], np.ones((1, 50, 2)))


@pytest.mark.parametrize("mode", I.MODES)
def test_stream(sample, mode):
    c, x = sample
    net = model(mode)
    y = net(I.prepare(x, mode))
    a, _ = S.acquire(c)

    def pair(img):
        return (img.left, img.right if mode == "dual" else None)

    stream = O.Stream(net, a.start_up, *pair(a.frames[0]))
    for j in range(S.COUNT):
        s = 5 * j
        z = stream.update(
            j + 1, a.command[s : s + 5], a.gyro[s : s + 6], *pair(a.frames[j + 1])
        )
        assert np.array_equal(z.ground, x["ground"][0, j])
        assert np.allclose(z.velocity, y.velocity[0, j], rtol=0, atol=2e-6)
        assert np.allclose(z.weights, y.weights[0, j], rtol=0, atol=3e-6)
        assert abs(z.estimated_error_mps - y.scale[0, j]) < 1e-6
    assert sum(len(d) for d in stream.gate.memory) == M.MEMORY - 1


def test_right_loss_is_visible(sample):
    c, _ = sample
    a, _ = S.acquire(c)
    stream = O.Stream(model("dual"), a.start_up, a.frames[0].left, a.frames[0].right)
    result = stream.update(1, a.command[:5], a.gyro[:6], a.frames[1].left, None)
    assert result.available == (True, False)
    assert tuple(result.weights[2]) == (0.0, 0.0)
    with pytest.raises(ValueError):
        stream.update(3, a.command[5:10], a.gyro[5:11], None)
    with pytest.raises(ValueError, match="aborted"):
        stream.update(2, a.command[5:10], a.gyro[5:11], None)


def test_wrong_mode_and_gyro_end_drive(sample):
    c, _ = sample
    a, _ = S.acquire(c)
    old = model("mono")
    with pytest.raises(ValueError):
        O.Stream(old, a.start_up, a.frames[0].left, a.frames[0].right)
    v = O.Stream(old, a.start_up, a.frames[0].left)
    with pytest.raises(ValueError):
        v.update(1, a.command[:5], a.gyro[:5], a.frames[1].left)
    with pytest.raises(ValueError):
        replace(old, weights={**old.weights, "read.bias": np.zeros(3, "f4")})


@pytest.mark.parametrize("mode", I.MODES)
def test_torch_consistency(sample, mode):
    torch = pytest.importorskip("torch")
    from . import train

    torch.set_num_threads(1)
    torch.manual_seed(49)
    _, x = sample
    b = I.prepare(x, mode)
    q = train.pack(b, np.zeros((1, 50, 3), "f4"), "cpu")
    net = train.Gate(mode)
    with torch.no_grad():
        v, d = net(q)
    result = net.export()(b)
    assert np.allclose(v.numpy(), result.velocity, atol=1e-6, rtol=0)
    assert np.allclose(d.numpy(), result.scale, atol=1e-6, rtol=0)


def test_calibration_has_abstention():
    assert D.threshold(np.ones(18))["cut"] is None
    assert D.threshold(np.arange(19.0))["cut"] == 18.0
    v = (np.full(32, 0.02), np.full(32, 0.03), np.array(["other"] * 24 + ["loss"] * 8))
    audit = D.coverage(D.fit(v), v)
    assert audit["conditional"]["declined"] == 8
    assert audit["conditional"]["covered"] == 24 and audit["pooled"]["covered"] == 32
