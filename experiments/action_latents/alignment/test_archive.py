"""Raw crop, projection, checkpoint and dependency-boundary tests."""

from __future__ import annotations
import numpy as np
import pytest

from rover_replay.records import digest
from .. import corpus
from . import archive, compare, surface


def frame():
    v = np.arange(120, dtype=float)
    planar = np.rint(6 + 4.36 * v).astype(np.uint16)
    return np.broadcast_to(planar[None, :, None], (2, 120, 192)).copy()


def test_depth_and_voids():
    b = frame()
    b[1, 44:60, 70:100] += 61
    b[1, 66, 36] += 300
    out = surface.soften(surface.project(b))
    assert out.usable.all() and out.raised.shape == (2, 16, 48)
    assert not out.raised[0].any() and out.raised[1, 8, 20] > 0.9
    assert out.raised[1, 12, 9] == 0
    b[0, :, 48:144] = 0
    b[1] = 0
    missing = surface.project(b)
    assert not missing.usable.any() and not missing.support.any()
    with pytest.raises(ValueError):
        surface.project(b[:, ::2, ::2])


def test_crop():
    x = np.random.default_rng(114).integers(20, 200, (3, 60, 96, 3), dtype="u1")
    a, ok = compare.pixels(x)
    x[:, :8] = 0
    x[:, 40:] = 255
    b, ok2 = compare.pixels(x)
    assert np.array_equal(a, b) and ok.all() and ok2.all()
    x[0] = 0
    x[1, :, 24:72] = 0
    x[2] = 120
    assert not compare.pixels(x)[1].any()
    with pytest.raises(ValueError):
        compare.pixels(x.astype(float))


def test_shape_mass_and_shared_support():
    r = np.random.default_rng(773).random((3, 16, 48)).astype("f")
    w = np.ones_like(r)
    w[:, 3] = 0
    q = r.copy()
    q[:, 3] = 0
    assert np.array_equal(compare.evidence(r, q, w), compare.evidence(r, r, w))
    assert not compare.disagreement(r, q, w).any()
    q[0] = 0
    assert compare.disagreement(r, q, w)[0] > 0
    q[0, 3] = np.nan
    with pytest.raises(ValueError):
        compare.evidence(r, q, w)


def test_archive():
    data = {k: np.ones(s, dtype="f") for k, s in archive.SHAPES.items()}
    blob = corpus.encode(data)
    d = archive.decode(blob, digest(blob))
    assert not d["scale"].flags.writeable
    with pytest.raises(ValueError):
        archive.decode(blob, "0" * 64)
    for key, value in (
        ("scale", np.zeros(21, dtype="f")),
        ("center", np.full(21, np.inf, dtype="f")),
        ("0.bias", np.ones(24, dtype="f")),
    ):
        bad = corpus.encode(data | {key: value})
        with pytest.raises(ValueError):
            archive.decode(bad, digest(bad))


def test_portable_readout():
    import torch
    from . import model

    rng = np.random.default_rng(889)
    with torch.random.fork_rng():
        torch.manual_seed(1)
        net = model.network()
        read = torch.nn.Sequential(
            torch.nn.Linear(21, 16), torch.nn.SiLU(), torch.nn.Linear(16, 1)
        )
    x = rng.normal(size=(3, 4, 32, 96)).astype("f")
    h = rng.normal(size=(3, 21)).astype("f")
    w = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    w.update({"read." + k: v.detach().numpy() for k, v in read.state_dict().items()})
    w.update(scale=np.ones(21, dtype="f"), center=np.zeros(21, dtype="f"))
    with torch.no_grad():
        a = net(torch.from_numpy(x)).sigmoid()[:, 0].numpy()
        b = read(torch.from_numpy(h)).numpy()[:, 0]
    np.testing.assert_allclose(archive.infer(x, w), a, rtol=0, atol=1e-5)
    np.testing.assert_allclose(archive.head(w, h), b, rtol=0, atol=1e-5)
    with pytest.raises(ValueError):
        archive.infer(x[:, :, ::2], w)
