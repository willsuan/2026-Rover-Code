"""Back-project known planes and control availability of image channels."""

from types import SimpleNamespace
import cv2
import numpy as np
import pytest
from hazard_map import features
from single_survey.test_projection import planar
from terrain_forecast import sensor as S

from . import measure as M


@pytest.mark.parametrize("k", range(5))
def test_height_sweep(k):
    # On a front-facing floor, depth is constant across each scan line.
    # Construct a right image by translating that line by its known disparity.
    plane = (0, 0, -0.42)
    y, x = np.indices(S.SHAPE, dtype="f4")
    left = np.random.default_rng(774).integers(0, 256, S.SHAPE, dtype="u1")
    d = planar(plane, M.HEIGHTS[k]).astype("f4") / (S.STRIDE * S.MULTIPLIER)
    right = cv2.remap(left, x + d, y, cv2.INTER_LINEAR)
    a = M.appearance(np.stack([left, right]), plane)
    assert a.shape == (6, *features.PLAN) and a.dtype == np.float32
    assert a[:5].mean((1, 2)).argmax() == k
    assert a[k].mean() > 0.79
    assert (a[:5].argmax(0) == k).mean() > 0.65
    # Nearby planes can be ambiguous, but grossly different heights separate.
    assert a[k].mean() - a[0 if k >= 2 else -2].mean() > 0.35
    darker = M.appearance(np.stack([left, (right * 0.75 + 20).astype("u1")]), plane)
    np.testing.assert_allclose(darker[k].mean(), a[k].mean(), atol=0.02)
    inverted = M.appearance(np.stack([left, 255 - right]), plane)
    np.testing.assert_allclose(inverted[:5], -a[:5], atol=2e-5)
    assert not M.appearance(np.zeros((2, *S.SHAPE), "u1"), plane).any()


def test_units_and_reciprocal_cutoff(monkeypatch):
    valid = np.ones(S.SHAPE, bool)
    valid[0, 0] = False
    error = np.zeros(S.SHAPE)
    error[1, :3] = [np.inf, 1.01, 1.0]

    def match(images, algorithm):
        assert algorithm == "three" and images.camera == M.CAM
        return SimpleNamespace(
            disparity=np.full(S.SHAPE, 5.25, "f4"), valid=valid, error=error
        )

    monkeypatch.setattr(M.matcher, "match", match)
    v = M.disparity(np.full((2, *S.SHAPE), 89, "u1"))
    assert v.dtype == np.uint16 and (v == 0).sum() == 3
    assert v[1, 2] == 5.25 * S.STRIDE * S.MULTIPLIER


def test_uniform_camera_withholds_geometry():
    p = np.full((2, *S.SHAPE), 128, "u1")
    q = M.read(p)
    assert q.patch.preview.plane is None
    assert not q.agreement.any() and not q.patch.channels.any()
    for bad in (p[0], p.astype("i2"), p[None], p[:, :, :-1], None):
        with pytest.raises(ValueError):
            M.read(bad)


@pytest.mark.parametrize("batch", [(), (2,)])
def test_shared_and_held_channels(batch):
    rng = np.random.default_rng(4321)
    x = rng.normal(size=(*batch, *features.SHAPE)).astype("f2")
    y = rng.normal(size=(*batch, 6, *features.PLAN)).astype("f2")
    original = x.copy()
    for arm in M.ARMS:
        cols = M.channels(arm)
        assert len(set(cols)) == len(cols) == 16
        z = M.inputs(x, y, arm)
        np.testing.assert_array_equal(z[..., M.KEEP, :, :], x[..., M.KEEP, :, :])
        if arm == "depth":
            np.testing.assert_array_equal(z, x)
        elif arm == "reduced":
            assert not z[..., M.SPARE, :, :].any()
        else:
            np.testing.assert_array_equal(z[..., M.SPARE, :, :], y)
    np.testing.assert_array_equal(x, original)
    with pytest.raises(ValueError):
        M.inputs(x, y, "both")
    with pytest.raises(ValueError):
        M.inputs(x, y.astype("f4"), "agreement")
    with pytest.raises(ValueError):
        M.inputs(x, y[..., :5, :, :], "agreement")
