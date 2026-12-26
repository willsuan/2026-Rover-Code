"""Check native distances independently of any simulated outcome."""

import numpy as np
import pytest

from . import geometry, planner

kernel = pytest.importorskip("_swept_clearance")


def evaluate(poses, boxes, shafts, hubs=None):
    if hubs is None:
        hubs = np.array([[5.0, 5.0]])
    return kernel.sweep(poses, boxes, shafts, hubs, 0.025, 0.14, 0.045)


def test_reference_distance_random_axes_and_rotated_paths():
    from single_survey.link_gap import segment_gap

    rng = np.random.default_rng(983339)
    poses = rng.uniform([-0.5, -0.5, -2], [0.5, 0.5, 2], (128, 5, 3))
    axes = rng.uniform([-0.6, -0.6, 0.10], [0.6, 0.6, 0.47], (8, 2, 3))
    boxes = np.array([[-0.1, -0.13, 0.06, 0.07, 0.12], [0.38, 0.21, 0.55, 0.28, 0.18]])
    got = evaluate(poses, boxes, axes.reshape(8, 6))
    x, y, yaw = (p[:, :, None, None] for p in np.moveaxis(poses, 2, 0))
    c, s = np.cos(yaw), np.sin(yaw)
    transformed = np.broadcast_to(axes, (*poses.shape[:2], *axes.shape)).copy()
    transformed[..., 0] = x + c * axes[..., 0] - s * axes[..., 1]
    transformed[..., 1] = y + s * axes[..., 0] + c * axes[..., 1]
    for k, (x0, y0, x1, y1, top) in enumerate(boxes):
        gap, _, _ = segment_gap(
            transformed.reshape(-1, 2, 3), [x0, y0, 0], [x1, y1, top], 0.025
        )
        want = np.minimum(0.5, gap.reshape(len(poses), -1).min(axis=1))
        np.testing.assert_allclose(got[:, k, 0], want, atol=2e-8, rtol=0.0)


def test_end_sphere_can_be_clear_at_shaft_intersection():
    pair = np.array([[0.0, 0.0, 0.135, 0.30, 0.0, 0.17]])
    poses = np.zeros((1, 1, 3))
    block = np.array([[0.065, -0.1, 0.21, 0.1, 0.13]])
    assert evaluate(poses, block, pair)[0, 0, 0] < 0
    assert evaluate(poses, block, np.tile(pair[:, :3], 2))[0, 0, 0] > 0.039


def test_rotated_tire_support_and_world_axes():
    poses = np.array([[[0.0, 0.0, 0.0]], [[0.0, 0.0, np.pi / 2]]])
    boxes = np.array([[0.18, -0.03, 0.22, 0.03, 0.12]])
    got = evaluate(poses, boxes, np.ones((1, 6)), np.zeros((1, 2)))
    np.testing.assert_allclose(got[:, 0, 1], [0.04, 0.135], atol=1e-12)


def test_sparse_poses_do_not_establish_swept_clearance():
    poses = np.array([[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]]])
    box = np.array([[0.57, 0.35, 0.63, 0.38, 0.13]])
    coarse = geometry.clearance(poses, box)[0, 0, 0]
    fine = planner.interpolate(planner.interpolate(poses))
    assert 0 < coarse < geometry.sampling_allowance(poses)[0]
    assert geometry.clearance(fine, box)[0, 0, 0] < 0


def test_reject_bad_shape_alignment_and_values():
    box = np.array([[0.57, 0.35, 0.63, 0.38, 0.13]])
    shaft = np.ones((1, 6))
    unaligned = np.ndarray((1, 1, 3), "f8", buffer=bytearray(25), offset=1)
    for poses in (np.ones((2, 1)), np.full((2, 2, 3), np.nan), unaligned):
        with pytest.raises(ValueError):
            evaluate(poses, box, shaft)
    for bounds in (box[:, [2, 1, 0, 3, 4]].copy(), np.zeros((1, 5)), box * np.inf):
        with pytest.raises(ValueError):
            evaluate(np.zeros((1, 1, 3)), bounds, shaft)
    with pytest.raises(ValueError):
        evaluate(np.zeros((1, 1, 3)), box, -shaft)


def test_tire_separation_matches_projection_of_all_four_corners():
    rng = np.random.default_rng(983339)
    poses = rng.uniform(-1.8, 1.8, (96, 9, 3))
    blocks = np.array([[-0.1, -0.1, 0.1, 0.1, 0.1], [0.8, -0.4, 1.5, 0.25, 0.1]])
    hubs = rng.uniform(-0.65, 0.65, (6, 2))
    got = evaluate(poses, blocks, np.ones((1, 6)), hubs)
    signs = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    corners = hubs[:, None] + signs * [0.14, 0.045]
    yaw = poses[:, :, 2]
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.stack([np.stack([c, s], 2), np.stack([-s, c], 2)], 2)
    axes = np.concatenate((local, np.broadcast_to(np.eye(2), local.shape)), axis=2)
    points = np.einsum("wcj,btjk->btwck", corners, local) + poses[:, :, None, None, :2]
    projected = np.einsum("btwck,btak->btwca", points, axes)
    for j, box in enumerate(blocks):
        points = np.where(signs > 0, box[2:4], box[:2])
        target = np.einsum("ck,btak->btca", points, axes)[:, :, None]
        gaps = np.maximum(
            projected.min(axis=3) - target.max(axis=3),
            target.min(axis=3) - projected.max(axis=3),
        )
        expected = np.minimum(0.5, gaps.max(axis=3).min(axis=(1, 2)))
        np.testing.assert_allclose(got[:, j, 1], expected, atol=1.0e-12)
