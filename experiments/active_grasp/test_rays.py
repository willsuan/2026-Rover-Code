"""Direct support, geometry, calibration and numeric integrity."""

from __future__ import annotations

from dataclasses import replace
import shutil

import numpy as np
import pytest

from grip_depth.scene import Rig
from . import bundles, calibrate, motion, rays


def constant(height=0.034):
    rig = Rig(np.diag([1.0, -1.0, -1.0]), 0.68)
    rgb = np.zeros((5, 160, 160, 3), np.uint8)
    z = np.full(rgb.shape[:-1], rig.depth_at_origin - height, np.float32)
    return rig, rgb, z


def test_convex_direct_support():
    rig, rgb, z = constant()
    z[:3, 52, 90] = np.nan
    z[:, 10:13] = np.nan
    q = rays.observe(z, 178.0, rig)
    f = rays.features(q, rgb)
    model = bundles.load().model
    weights = model.weights(f.signals)
    assert np.all(weights >= 0)
    assert np.allclose(weights.sum(-1), 1)
    for k in (*rays.KERNELS, "learned"):
        value = f.estimate(k, model)
        assert np.isnan(value[52, 90]) and np.isnan(value[10:13]).all()
        assert np.isfinite(value).sum() == q.valid.sum()
        assert np.allclose(q.height(value[q.valid]), 0.034, atol=2e-6)
        assert np.allclose(q.depth(value)[q.valid], z[-1, q.valid], atol=2e-6)


def test_changed_camera_and_input():
    rig, rgb, z = constant()
    with pytest.raises(ValueError, match="camera"):
        rays.observe(z, 178.0, replace(rig, rotation=np.eye(3) * 2))
    with pytest.raises(ValueError, match="guide"):
        rays.features(rays.observe(z, 178.0, rig), rgb[:-1])
    z[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="depth"):
        rays.observe(z, 178.0, rig)


def test_sparse_or_blank_never_stationary():
    x = np.zeros(rays.SHAPE)
    assert motion.disagreement(x, x).score == 1.0
    x[35:65, 52:92] = 0.032
    assert motion.disagreement(x, x).score == 0.0
    assert motion.disagreement(x, np.roll(x, 9, axis=0)).score > 0.1
    x[:, 55:] = np.nan
    assert motion.disagreement(x, x).score == 1.0


def test_calibration_is_bound_to_fitted_kernel(tmp_path):
    b = bundles.load()
    other = replace(b.model, offset=np.zeros_like(b.model.offset))
    with pytest.raises(ValueError, match="limits"):
        calibrate.load(bundles.ROOT / "motion.json", other)
    directory = shutil.copytree(bundles.ROOT, tmp_path / "models")
    (directory / "kernel.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="kernel"):
        bundles.load(directory)
