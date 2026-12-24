"""Frame, resolution and nominal link checks independent of a full replay."""

from types import SimpleNamespace

import numpy as np
import pytest
from . import impact as I


def test_disc_gap_rectangular_box_and_corner():
    box = SimpleNamespace(x=1.0, y=2.0, half_length=0.5, half_width=0.25)
    pts = np.array([[1.0, 2.0], [1.5, 1.75], [0.2, 1.35], [1.7, 2.0], [1.0, 2.35]])
    np.testing.assert_allclose(
        I.signed_gap(pts, box, 0.1), [-0.35, -0.1, 0.4, 0.1, 0.0], atol=1e-12
    )


def test_registration_keeps_nonzero_poses_and_yaw():
    origin = np.array([1.0, 5.0, np.pi / 2])
    p = np.array([[1.0, 5.0, np.pi / 2], [0.5, 6.0, np.pi / 2 + 0.2]])
    rel = I.surface.camera_frame(p[None], origin)[0]
    np.testing.assert_allclose(rel, [[0, 0, 0], [1.0, 0.5, 0.2]], atol=1e-14)
    np.testing.assert_allclose(I.to_world(rel[:, :2], origin), p[:, :2], atol=1e-14)
    for k in range(6):
        want = I.endpoint(p, k)
        np.testing.assert_allclose(
            I.to_world(I.endpoint(rel, k), origin), want, atol=1e-14
        )


def test_interpolation_avoids_heading_wrap():
    poses = np.array([[0, 0, np.pi - 0.1], [1.0, 2.0, -np.pi + 0.1]])
    p = I.densify(poses)
    assert p.shape == (11, 3)
    np.testing.assert_allclose(p[5], [0.5, 1.0, np.pi], atol=1e-14)


@pytest.mark.parametrize(
    "px,ax,category",
    [(0.0, 0.0, "planned"), (0.5, 0.0, "executed"), (0.5, 0.4, "outside_proxy")],
)
def test_categories_are_distinct(px, ax, category):
    u, v = I.surface.chassis()[0]
    box = SimpleNamespace(x=u, y=v, half_length=0.1, half_width=0.1, height=0.12)
    course = SimpleNamespace(ground=SimpleNamespace(patches=[box]))
    p = np.zeros((2, 3))
    grid = np.zeros(I.preview.SHAPE[1:], bool)
    x = dict(intended=p + [px, 0, 0], origin=p[0], poses=p, raised=grid, support=grid)
    hit = dict(
        component="arm_" + I.surface.WHEEL_BODIES[0],
        obstacle="patch_0",
        capsule_end_m=[u, v, 0.1],
        radius_m=0.025,
    )
    event = I.geometry(x, course, hit, p + [ax, 0, 0])
    assert event["category"] == category and event["link_at_impact_m"] < 0
    assert I.geometry(x, course, dict(hit, obstacle="ground"), p) == dict(
        category="other"
    )
