import numpy as np
import pytest
from contact_study.evidence import front
from terrain_forecast import preview
from . import geometry as g


def test_oldest_past_is_ignored_and_command_response_is_causal():
    past = np.zeros((20, 2), np.float32)
    plans = np.zeros((7, 20, 2), np.float32)
    plans[:, 8:] = 0.6
    x = g.filtered(past, plans)
    assert not x[:, :8].any()
    np.testing.assert_allclose(x[:, 8, 0], 0.0036)
    assert not x[:, :, 1:].any()
    past[:10] = 0.8
    assert np.array_equal(g.filtered(past, plans), x)
    past[-1, 1] = 0.6
    assert (g.filtered(past, plans)[:, 0, 2] > 0).all()
    with pytest.raises(ValueError):
        g.filtered(past, plans[:6])
    past[0, 0] = np.nan
    with pytest.raises(ValueError):
        g.filtered(past, plans)


def test_nominal_geometry_moves_with_body_and_keeps_both_sides():
    pose = np.zeros((7, 20, 3))
    pose[2, 1] = [0.25, -0.6, np.pi / 2]
    points = g.links(pose)
    np.testing.assert_allclose(points[0, 0], front())
    a, b = front().astype(float).T
    np.testing.assert_allclose(points[2, 2], np.stack([0.25 - b, -0.6 + a], -1))
    with pytest.raises(ValueError):
        g.links(pose[:-1])


def test_degenerate_edges_and_point_on_segment():
    pose = np.zeros((7, 20, 3))
    pose[1, :, 0] = 0.4
    positions = g.links(pose)
    xy = front()[:1].astype(float) + [0.2, 0]
    swept, discrete = g.distance2(xy, positions)
    np.testing.assert_allclose(swept[1, 0], 0, atol=1e-25)
    np.testing.assert_allclose(swept[0, 0], 0.04)
    np.testing.assert_allclose(discrete[:, 0], 0.04)
    assert (swept <= discrete + 1e-13).all()


def test_distance_matches_a_separate_scalar_projection():
    rng = np.random.default_rng(993)
    xy = rng.normal(size=(12, 2))
    vertices = g.links(rng.normal(size=(7, 20, 3)))
    actual, _ = g.distance2(xy, vertices)

    def squared(x, a, b):
        v = b - a
        if v @ (x - a) <= 0:
            return float((x - a) @ (x - a))
        if v @ (x - b) >= 0:
            return float((x - b) @ (x - b))
        dx, dy = x - a
        return (dx * v[1] - dy * v[0]) ** 2 / float(v @ v)

    expected = [
        [
            min(
                squared(q, t, k)
                for a, b in zip(z, z[1:])
                for t, k in zip(a, b, strict=True)
            )
            for q in xy
        ]
        for z in vertices
    ]
    np.testing.assert_allclose(actual, expected, atol=1e-14)


def test_stereo_support_height_and_plan_reordering():
    field = np.zeros(preview.SHAPE)
    poses = np.zeros((7, 20, 3))
    poses[:, :, 0] = np.arange(7)[:, None] * 0.2
    with pytest.raises(ValueError, match="missing"):
        g.proximity(field, poses)
    field[1] = 1
    field[0, 31, 4] = 0.065
    above = g.proximity(field, poses)
    points, weights = g.points(field)
    np.testing.assert_allclose(points, [[0.725, 0.375]])
    np.testing.assert_allclose(weights, 0.5)
    assert np.all(above.swept + 1e-14 >= above.poses)
    assert 0 < above.swept[0] < above.swept[1] < above.swept[2] < 0.5
    order = [3, 0, 5, 4, 6, 1, 2]
    np.testing.assert_allclose(
        g.proximity(field, poses[order]).swept, above.swept[order]
    )
    field[1, 31, 4] = 0
    assert not g.proximity(field, poses).swept.any()
    field[1, 31, 4] = -1
    with pytest.raises(ValueError):
        g.points(field)
