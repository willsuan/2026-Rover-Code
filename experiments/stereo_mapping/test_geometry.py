"""Small, fully synthetic tests of correspondence, occlusion and state order."""

import cv2 as cv
import numpy as np
import pytest

from stereo_odometry import motion
from stereo_quality.data import Images, Stereo

from . import cloud, geometry as g, memory, rays


CAMERA = Stereo(160, 112, 120.0, 80.0, 56.0, 0.0, 0.2, 32)


def plane(shift=0):
    base = np.random.default_rng(1234).integers(0, 256, CAMERA.shape, dtype=np.uint8)
    left = np.roll(cv.GaussianBlur(base, (3, 3), 0.65), -shift, axis=1)
    return Images(CAMERA, left, np.roll(left, -12, axis=1))


def full(value):
    ones = np.ones(CAMERA.shape, np.float32)
    return g.Depth(ones * value, ones)


def test_plane_transport_and_direction():
    target = g.project(CAMERA, full(12), g.right_from_left(CAMERA))
    assert np.allclose(target.d[1:-1, :145], 12)
    assert not target.valid[:, -11:].any()
    pose = np.eye(4)
    pose[2, 3] = -0.4
    closer = g.project(CAMERA, full(12), pose)
    np.testing.assert_allclose(closer.d[8:-8, 8:-8], 15, atol=1e-5)
    pose[2, 3] = -3
    assert not g.project(CAMERA, full(12), pose).valid.any()


def test_occlusion_and_missing_support():
    x, y, d, w = np.asarray([[4, 4, 7], [3, 3, 6], [5, 10, 8], [1, 0.5, 1]], np.float32)
    value = g.splat(CAMERA.shape, x, y, d, w)
    assert value.d[3, 4] == 10
    assert value.weight[3, 4] == 0.5
    assert value.d[6, 7] == 8
    assert value.valid.sum() == 2
    assert np.array_equal(value.d > 0, value.valid)


def test_fusion_is_bounded_and_forgets():
    original = full(12)
    near = g.fuse(full(12.5), original)
    assert np.all((near.d > 12) & (near.d < 12.5))
    assert np.array_equal(g.fuse(full(25), near).d, full(25).d)
    for _ in range(20):
        near = g.fuse(original, near)
    assert near.weight.max() <= 2.5
    empty = g.Depth(np.zeros_like(near.d), np.zeros_like(near.weight))
    for _ in range(20):
        near = g.fuse(empty, near)
    assert not near.valid.any()
    assert not near.d.any()


def test_epipolar_sweep_uses_both_old_cameras():
    x, y = g.grid(CAMERA)
    sweep = rays.backward(CAMERA, np.eye(4), x, y)
    a, b, v, ok = sweep(full(12).d)
    np.testing.assert_allclose(a, x + 12, atol=1e-5)
    np.testing.assert_allclose(b, x, atol=1e-5)
    np.testing.assert_allclose(v, y, atol=1e-5)
    assert ok.all()
    pair = plane()
    z = rays.describe(pair, pair.left, full(12), np.eye(4))
    assert z.data.shape[1] == len(rays.INPUT)
    assert np.max(np.abs(z.data[:, rays.INPUT.index("last_right")])) < 1e-3
    c = z.data[:, [rays.INPUT.index(f"right_cost_{k}") for k in rays.OFFSETS]]
    assert c[:, 1].mean() < 0.01
    assert c[:, 0].mean() > 5 and c[:, 2].mean() > 5


def test_pose_from_only_current_left_and_previous_depth():
    pair = plane()
    next_pair = plane(3)
    old = memory.update(pair, None)
    result = memory.predict(old, next_pair.left)
    assert result.pose.inliers > 20
    np.testing.assert_allclose(
        result.pose.current_from_previous[:3, 3], [-0.05, 0, 0], atol=0.015
    )
    assert np.array_equal(result.right_prior.d, memory.single(old, result.pose).d)
    with pytest.raises(motion.Lost):
        memory.predict(old, np.zeros_like(pair.left))


def test_cloud_uses_fresh_sites_and_world_frame():
    left = plane().left
    pose = np.eye(4)
    pose[0, 3] = 2
    measured = full(12)
    measured.weight[:, :80] = 0
    measured.d[:, :80] = 0
    frame = cloud.samples(CAMERA, left, measured, full(12), pose, 1)
    assert len(frame) and np.min(frame[:, 0]) >= 2
    np.testing.assert_allclose(frame[:, 2], 2, atol=1e-5)
    second = frame.copy()
    second[:, 6:8] = 3
    merged = cloud.merge([frame, second])
    assert merged.dtype == np.dtype("<f4")
    assert merged.shape[1] == len(cloud.COLUMNS)
    assert np.all(merged[:, 6] == 1) and np.all(merged[:, 7] == 3)
    np.testing.assert_allclose(merged[:, 10], -1, atol=1e-4)
    with pytest.raises(ValueError, match="no stereo"):
        cloud.merge([])


def test_invalid_depth_and_nonrigid_motion_rejected():
    z = np.zeros(CAMERA.shape, np.float32)
    with pytest.raises(ValueError, match="support"):
        g.Depth(z, np.ones_like(z))
    with pytest.raises(ValueError, match="transport"):
        g.project(CAMERA, full(12), np.diag([-1, 1, 1, 1]))


def test_saturated_surfels_stay_in_range_after_weighting():
    samples = np.zeros((4000, len(cloud.COLUMNS)), dtype=np.float32)
    samples[:, 0] = np.arange(len(samples)) * 0.06
    samples[:, 3] = 255
    samples[:, 4] = np.linspace(0.2, 1, len(samples))
    samples[:, 10] = -1
    values = cloud.merge([samples])
    assert values[:, 3].max() <= 255
    assert values[:, 3].min() > 254.99
