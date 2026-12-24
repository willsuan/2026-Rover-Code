"""Independent checks of 3D shaft clearance and frame registration."""

import numpy as np
import pytest

from .link_gap import reference, relocate, segment_gap


def test_shaft_near_top_corner_end_misses():
    # Orthogonal projection of (0,1,1) to the diagonal is interior.
    axis = np.array([[[-0.4, 1.1, 1.0], [0.0, 1.1, 1.4]]])
    gap, t, end = segment_gap(axis, [0, 0, 0], [1, 1, 1], 0.31)
    np.testing.assert_allclose(
        [gap[0], t[0], end[0]], [-0.01, 0.5, np.sqrt(0.17) - 0.31], atol=1e-10
    )


def test_entry_face_exact_caps_and_degenerate_axis():
    axes = np.array(
        [
            [[-2, 0.5, 0.5], [2, 0.5, 0.5]],
            [[2, 0.5, 0.5], [3, 0.5, 0.5]],
            [[3, 0.5, 0.5], [2, 0.5, 0.5]],
            [[0.5, 0.5, 1.1], [0.5, 0.5, 1.1]],
            [[0.5, 0.5, 1.1], [0.9, 0.9, 1.1]],
        ]
    )
    gap, t, end = segment_gap(axes, [0, 0, 0], [1, 1, 1], 0.1)
    np.testing.assert_allclose(gap, [-0.1, 0.9, 0.9, 0, 0], atol=1e-12)
    np.testing.assert_allclose(t, [0.5, 0, 1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(end, [1.9, 0.9, 1.9, 0, 0], atol=1e-12)
    with pytest.raises(ValueError):
        segment_gap(axes, [0, 0, 2], [1, 1, 1], 0.1)


def test_random_capsules_compared_to_brute_force_and_reversal():
    rng = np.random.default_rng(43566)
    axes = rng.uniform(-2, 2, (50, 2, 3))
    lo, hi = np.array([-0.2, -0.4, -0.7]), np.array([0.5, 0.2, 0.9])
    gap, t, _ = segment_gap(axes, lo, hi, 0.04)
    np.testing.assert_allclose(
        gap, segment_gap(axes[:, ::-1], lo, hi, 0.04)[0], atol=2e-10
    )
    assert np.all((t >= 0) & (t <= 1))
    grid = np.linspace(0, 1, 20001)[:, None]
    for i, (a, b) in enumerate(axes):
        points = a * (1 - grid) + b * grid
        closest = np.maximum(0, np.maximum(lo - points, points - hi))
        dist = np.linalg.norm(closest, axis=-1).min() - 0.04
        assert gap[i] - 1e-10 <= dist <= gap[i] + np.linalg.norm(b - a) / 40000 + 1e-10


def test_hold_height_and_tilt_fixed_and_register_measured_start():
    axis = np.array([[0.5, 2, 0.01], [1, 3, 0.2]])
    pose = np.array([1.0, 2.0, np.pi / 2])
    path = np.stack((pose, np.array([0.0, 1.0, 0.0])))
    moved = relocate(axis, pose, path)
    np.testing.assert_allclose(moved[0], axis, atol=1e-14)
    np.testing.assert_allclose(moved[1], [[0, 1.5, 0.01], [1, 1, 0.2]], atol=1e-14)
    origin = np.array([50.0, 10.0, np.pi])
    cmd = np.array([origin, [49.0, 10.0, np.pi + 0.1]])
    actual = reference(dict(origin=origin, intended=cmd, poses=path))
    np.testing.assert_allclose(
        actual[[0, -1]], [pose, pose + [0.0, 1.0, 0.1]], atol=1e-14
    )
