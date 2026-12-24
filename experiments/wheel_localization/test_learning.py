import numpy as np
import pytest

from . import features as F, signals as S, tapes as T, model as M
from rover_replay.records import seal, canonical, digest


def example(n=64):
    rng = np.random.default_rng(92)
    raw = rng.uniform(-0.75, 0.75, size=(n, 16, 9)).astype(np.float32)
    y = raw[..., 2:8].mean(2) * 0.16
    label = S.integrate(np.stack((y, 0.13 * raw[..., -1]), axis=2), raw[..., -1])
    return T.Tape(raw, label.astype(np.float32))


def test_ridge_recovers_simple_local_motion():
    data = example()
    weights = M.ridge(data)
    x = S.Evidence.select(data.raw, "six")
    y = M.Model("ridge", weights)(x)
    assert np.mean(abs(y.track(x) - data.truth)) < 1.0e-4


def test_portable_reader_detects_corruption(tmp_path):
    w = M.ridge(example())
    raw = M.numeric(w)
    d = tmp_path / "ridge"
    seal(d / "weights.npz", raw)
    meta = (
        canonical(
            dict(
                format="wheel-observer-1",
                sources={"fit": "demo"},
                kind="ridge",
                sha=digest(raw),
            )
        )
        + b"\n"
    )
    seal(d / "fit.json", meta)
    result = M.Model.load(tmp_path, "ridge")
    assert result.key == digest(meta)
    (d / "weights.npz").write_bytes(raw + b"x")
    with pytest.raises(ValueError):
        M.Model.load(tmp_path, "ridge")


def test_torch_export_deterministic_for_all_layouts():
    torch = pytest.importorskip("torch")
    from . import train

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        data = example()
        check = (data.take(slice(0, 20)), data.take(slice(20, 40)))
        recipe = train.Recipe(batch=12, epochs=2)
        for k in ("point", "temporal"):
            a, logs = train.fit(k, recipe, data, check)
            b, again = train.fit(k, recipe, data, check)
            assert canonical(logs) == canonical(again)
            assert M.numeric(a) == M.numeric(b)
            x = M.Model(k, a)
            assert train.compare(x, check) < 1.0e-5
            assert a["embed.weight"].shape == (F.HIDDEN, F.WIDTH)
    finally:
        torch.set_num_threads(threads)
