"""Known camera turns including effectively infinite and uncertain stereo patches."""

import numpy as np
import pytest

from ..attitude import exp
from . import angles, observations, support


def example(*, zero=False, noise=False, angle=(0.0004, -0.0005, 0.00012)):
    rng = np.random.default_rng(443)
    anchor = rng.uniform([42.0, 28.0], [470.0, 192.0], size=(165, 2))
    d0 = np.zeros(len(anchor)) if zero else rng.uniform(0.1, 4.5, len(anchor))
    pose = np.eye(4)
    pose[:3, :3] = exp([0.02, 0.04, -0.03])
    pose[:3, 3] = [0.04, -0.30, 1.53]
    rays = (support.bearings(anchor) - pose[:3, 3] * d0[:, None] / support.FB) @ pose[
        :3, :3
    ]
    current = support.pixel(rays)
    d1 = d0 / rays[:, 2]
    if noise:
        current[::8] += [2.9, -2.3]
        current += rng.normal(0, 0.018, size=current.shape)
    pose[:3, :3] = pose[:3, :3] @ exp(angle)
    tracks = support.Tracks(anchor, d0, current, d1)
    return dict(pose=pose.tolist(), tracks=observations.pack(tracks)), np.asarray(angle)


def test_rotation_sign_and_scale_without_finite_depth():
    event, angle = example(zero=True)
    for family in angles.FAMILIES:
        result = angles.adjust(event, family)
        assert result.reason == "accepted"
        np.testing.assert_allclose(result.omega, -angle, atol=1.5e-5)


def test_stereo_projection_jacobian_and_parallax_elimination():
    event, angle = example(angle=(0.0, 0.0, 0.0))
    pose = np.array(event["pose"])
    tracks = observations.unpack(event["tracks"])
    eq = angles.linear(tracks, pose, "joint")
    np.testing.assert_allclose(eq.residual, 0, atol=1e-10)
    # A right perturbation is expressed in the later camera coordinates.
    h = 1e-6
    for k, v in enumerate(h * np.eye(3)):
        plus = pose.copy()
        plus[:3, :3] = pose[:3, :3] @ exp(v)
        minus = pose.copy()
        minus[:3, :3] = pose[:3, :3] @ exp(-v)
        rays = (
            support.bearings(tracks.anchor)
            - pose[:3, 3] * tracks.disparity[:, None] / support.FB
        )
        j = (
            support.pixel(rays @ plus[:3, :3]) - support.pixel(rays @ minus[:3, :3])
        ) / (2 * h)
        np.testing.assert_allclose(j, eq.jacobian[:, :, k], atol=1e-6)
    epipolar = angles.linear(tracks, pose, "epipolar")
    # The constant-disparity column is precisely the parallax direction.
    np.testing.assert_allclose(
        epipolar.precision @ eq.jacobian[:, :, 3:4], 0.0, atol=1e-10
    )


def test_displacement_compensation_outlier_rejection_and_refusals():
    event, angle = example(noise=True)
    for family in ("joint", "signed", "epipolar"):
        result = angles.adjust(event, family)
        assert result.reason == "accepted"
        np.testing.assert_allclose(result.omega, -angle, atol=1.2e-4)
    bad, angle = example()
    for row in bad["tracks"]:
        row[0] = 150.0
    assert angles.adjust(bad, "joint").reason == "weak"
    huge, _ = example(zero=True, angle=(0.0, 0.008, 0.0))
    result = angles.adjust(huge, "rotation")
    assert result.omega is None


def test_update_only_rotates_the_designated_increment():
    rows = [dict(accepted=False, transform=None)]
    step = np.eye(4)
    step[:3, 3] = [0.0, 0.0, 0.2]
    rows.extend(dict(accepted=True, transform=step.tolist()) for _ in range(14))
    event, _ = example()
    update = angles.adjust(event, "signed")
    adjusted, stats = angles.apply(
        rows, [(8, update), (14, angles.Update("weak"))], 0.5
    )
    assert stats["active"] == 1 and stats["opportunities"] == 2
    assert adjusted[:8] == rows[:8] and adjusted[9:] == rows[9:]
    delta = np.array(adjusted[8]["transform"])
    np.testing.assert_array_equal(delta[:3, 3], step[:3, 3])
    np.testing.assert_allclose(delta[:3, :3], exp(0.5 * update.omega))
    with pytest.raises(ValueError, match="invalid camera"):
        angles.apply(rows, [(0, update)], 1.0)
