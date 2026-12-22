"""Numerical and shape checks for the optional native stereo head."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
from .policy import screen
from .speed import check
from .test_confidence import pair


def test_reverse_worker_matches_reference():
    with ThreadPoolExecutor(max_workers=1) as worker:
        for mode in ("block", "semi"):
            a = screen(pair(), mode)
            b = screen(pair(), mode, worker=worker)
            assert check(a, b) == 0


def weights():
    rng = np.random.default_rng(7754)
    return [
        rng.normal(0, 0.13, shape).astype(np.float32)
        for shape in ((16, 18), (16, 1), (8, 16), (8, 1), (1, 8), (1, 1))
    ]


@pytest.mark.parametrize("n", [1, 2, 63, 64, 65, 66, 127, 128, 129, 1024])
def test_tile_edges(n):
    mlp = pytest.importorskip("_stereo_mlp")
    params = weights()
    network = mlp.Network(params)
    data = np.random.default_rng(n).random((18, 2, n), dtype=np.float32)
    valid = (np.arange(2 * n).reshape(2, n) % 2) == 1
    y = network.predict(tuple(data), valid)
    ref = data.reshape(18, -1)
    for i in range(0, 6, 2):
        ref = params[i] @ ref + params[i + 1]
        if i < 4:
            ref = np.maximum(0.0, ref)
    desired = 1.0 / (1.0 + np.exp(-ref.reshape(2, n)))
    np.testing.assert_allclose(y, desired * valid, atol=1e-6)
    assert not network.predict(tuple(data), ~np.ones((2, n), bool)).any()


def test_native_shape_rejections():
    mlp = pytest.importorskip("_stereo_mlp")
    params = weights()
    for v in [np.zeros((18, 16), np.float32), np.full((16, 18), np.nan, np.float32)]:
        with pytest.raises(ValueError):
            mlp.Network([v] + params[1:])
    net = mlp.Network(params)
    planes = [np.ones((4, 5), np.float32) for _ in range(18)]
    for m in [np.ones((4, 4), bool), np.ones(4, bool)]:
        with pytest.raises(ValueError):
            net.predict(planes, m)
    with pytest.raises(TypeError):
        net.predict(planes, np.ones((4, 5), np.uint8))
    with pytest.raises(TypeError):
        net.predict(planes[:17], np.ones((4, 5), bool))
