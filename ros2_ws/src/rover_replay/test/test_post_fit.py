"""Joint fit checks use an independent, level-camera rendering path."""

from dataclasses import replace
import math

import numpy as np
import pytest

from perception import post_fit as fit
from perception.post_observation import Camera, Rejected
from rover_replay.camera import Rig, Post, render
from rover_replay.clock import Stamp
from rover_replay.geometry import Pose


def image(yaw, *, multiple=False, edge=0.20, brightness=1.0):
    p = Post(2.0, 0.0, 0.83, float(math.pi + yaw), 1, edge)
    posts = (p, replace(p, north=0.52)) if multiple else (p,)
    return render(
        Rig(),
        Pose(-0.30, -0.035, 0.0),
        posts,
        Stamp(1, 400, 1),
        1,
        np.random.default_rng(17),
        brightness=brightness,
    )


@pytest.mark.parametrize(
    "angle,count",
    [(0.0, 1), (0.2, 1), (0.61, 1), (0.85, 2), (math.pi / 3, 2), (-math.pi / 3, 2)],
)
def test_seam_and_one_face(angle, count):
    v = image(angle)
    r = fit.observe(v.gray, v.depth, v.camera, 1)
    assert r.faces == count
    assert r.optical_m == pytest.approx((0.0, 0.06, 2.0), abs=0.002)
    assert 0 < r.sigma_axis_m < 0.01 and r.max_disparity_p90 < 0.4


def test_finite_differences_of_all_four_unknowns():
    k = Camera(782, 432, 535.0, 543.0, 390.0, 215.0)
    face = fit.Face(
        np.ones((4, 2)),
        np.linspace(-0.23, 0.07, 19),
        np.linspace(0.63, 0.68, 19),
        14.0,
        1.0,
    )
    for theta in (-1.13, 0.95, 0.0):
        state = np.array([-0.21, 0.28, 1.54, theta])

        def residual(x):
            return fit.linearize(
                x, face, 0.0, k, 0.15, 0.2 / (2 * math.sqrt(3)), k.fx * 0.12
            )

        predicted = residual(state)
        for j, delta in enumerate(np.eye(4) * 1.0e-6):
            a, b = residual(state + delta), residual(state - delta)
            for name, attr in (
                ("pixels", "corner_jacobian"),
                ("disparity", "disparity_jacobian"),
            ):
                d = (getattr(a, name) - getattr(b, name)) / (2.0e-6)
                np.testing.assert_allclose(
                    getattr(predicted, attr)[..., j], d, atol=1.0e-6
                )


@pytest.mark.parametrize("scale", [0.965, 1.035, 1.4, 0.001, 1000.0])
def test_scale_is_checked_before_blending_depth_with_corner_evidence(scale):
    v = image(0.95)
    with pytest.raises(Rejected):
        fit.observe(v.gray, v.depth * scale, v.camera, 1)


def test_duplicated_role_wrong_id_nonphysical_size_and_mixed_returns():
    duplicate = image(0.18, multiple=True)
    with pytest.raises(Rejected):
        fit.observe(duplicate.gray, duplicate.depth, duplicate.camera, 1)
    for v, k in (
        (image(0.0), 32),
        (image(0.12, edge=0.19), 1),
        (image(0.7, edge=0.18), 1),
    ):
        with pytest.raises(Rejected):
            fit.observe(v.gray, v.depth, v.camera, k)
    v = image(0.3)
    for step in (2, 3, 5):
        damaged = v.depth.copy()
        damaged[:, ::step] *= 0.9
        with pytest.raises(Rejected):
            fit.observe(v.gray, damaged, v.camera, 1)


def test_format_limits_and_missing_ranges():
    v = image(0.3)
    for kwargs in (
        dict(marker_id=True),
        dict(marker_id=50),
        dict(marker_id=1, baseline=0.0),
        dict(marker_id=1, edge_m=0.2),
        dict(marker_id=1, face_m=math.inf),
    ):
        with pytest.raises(ValueError):
            fit.observe(v.gray, v.depth, v.camera, **kwargs)
    for g, z in (
        (v.gray[::2], v.depth),
        (v.gray, v.depth.T),
        (v.gray.astype("f4"), v.depth),
        (v.gray, np.full_like(v.depth, np.nan)),
        (np.zeros_like(v.gray), v.depth),
    ):
        with pytest.raises(Rejected):
            fit.observe(g, z, v.camera, 1)
