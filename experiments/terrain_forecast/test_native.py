"""Differential tests keep the NumPy observation path as the reference."""

import numpy as np
import pytest

from .native import Native
from .preview import SHAPE as FIELD, preview, directions
from .sensor import SHAPE, OFFSET, SCALE
from .tracks import tracks

ext = pytest.importorskip("_stereo_preview")


def view(seed):
    rng = np.random.default_rng(seed)
    # Inverse projection of a mildly sloping ground plane with a near obstacle.
    slope = rng.uniform(-0.075, 0.075, 2)
    level = rng.uniform(-0.49, -0.33)
    normal = np.array([-slope[0], -slope[1], 1])
    unit = directions()
    d = (level - normal @ OFFSET) / np.einsum("i,hwi->hw", normal, unit)
    xyz = OFFSET + d[..., None] * unit
    intercept = (xyz[..., 0] > 1.18) & (xyz[..., 0] < 1.55) & (xyz[..., 1] > 0.12)
    d[intercept] *= 0.87
    x = SCALE / d + rng.normal(0, 2.0, SHAPE)
    x[rng.random(SHAPE) < rng.uniform(0.0, 0.97)] = 0
    return np.rint(x).clip(0, 65535).astype(np.uint16)


@pytest.mark.parametrize("seed", [0, 2, 16, 100])
def test_projection_and_track_parity(seed):
    backend = Native()
    frame = view(seed)
    for d in [frame, np.zeros(SHAPE, np.uint16), np.full(SHAPE, 65535, np.uint16)]:
        reference = preview(d)
        result = backend.project(d)
        assert reference.points == result.points
        assert reference.reason == result.reason
        np.testing.assert_allclose(result.field, reference.field, atol=1e-7)
        if result.plane is not None:
            np.testing.assert_allclose(result.plane, reference.plane, atol=1e-10)
        else:
            assert reference.plane is None
        path = np.random.default_rng(seed).normal(0, 0.7, (7, 20, 3)).astype("f4")
        got = backend.sample(result.field[None], path)
        expected = tracks(reference.field[None], path)
        np.testing.assert_allclose(got, expected, atol=2e-7)
        np.testing.assert_array_equal(got[..., 1] > 0, expected[..., 1] > 0)


def test_unsupported_cells_stay_empty_and_off_map():
    camera = Native()
    path = np.zeros((256, 20, 3), np.float32)
    path[:, :, 0] = 1e10
    field = np.ones((1, *FIELD), np.float32)
    field[:, 0] *= 0.01
    assert not camera.sample(field, path).any()
    path[:, :, 0] = 1.0
    field[:, 1] = 0
    assert not camera.sample(field, path).any()


def test_strict_numpy_boundary():
    backend = Native()
    image = view(6)
    unaligned = np.ndarray(
        SHAPE, dtype=np.uint16, buffer=bytearray(image.nbytes + 1), offset=1
    )
    for d in (image.T, image[:-1], image.astype("i2"), image[:, ::-1], unaligned):
        with pytest.raises(ValueError):
            backend.project(d)
    x = np.zeros((3, 20, 3), np.float32)
    field = np.zeros((1, *FIELD), np.float32)
    for path in (
        x[:0],
        x[:, 1:],
        x.astype("f8"),
        np.repeat(x[:1], 257, axis=0),
        x * np.nan,
    ):
        with pytest.raises(ValueError):
            backend.sample(field, path)
    for f in (
        field[:0],
        field.astype(float),
        field[:, :, ::2],
        field * np.nan,
        field + 2,
    ):
        with pytest.raises(ValueError):
            backend.sample(f, x)
    with pytest.raises(ValueError):
        ext.Projector(directions(), OFFSET, float("nan"))
    with pytest.raises(ValueError):
        ext.tracks(field, np.zeros((6, 5, 3, 2)), np.zeros((1, 20, 4), np.float32))
