"""Projection geometry is a proposal mechanism. The original check remains final."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest
from arm_futures import candidates as C
from grip_depth.contact import DESTINATION
from grip_depth.placement import Landing

from . import projection as D, reader as R


def disks():
    return np.array([[0.0, 0.0, D.RADIUS], [0.0, 0.0, D.HAND]])


def test_union_of_blocked_intervals_and_touching_open_edges():
    blocked = np.array(
        [[-8.0, -3.0], [-6.0, 0.0], [0.0, 1.0], [0.4, 4.0], [11.0, 15.0]]
    )
    assert D.free_interval(0.0, -10, 10, blocked) == 0
    assert D.free_interval(-4.0, -7, 7, blocked) == 0
    assert D.free_interval(1.0, 0.1, 3, blocked) is None
    assert D.free_interval(2.0, 0.1, 5, blocked) == 4
    assert D.free_interval(12.0, -10, 10, blocked) == 10
    assert D.free_interval(0.0, 5, 4, blocked) is None


def test_optima_on_a_wall_a_corner_and_the_second_disk():
    simple = D.Domain(disks(), np.array([[2.0, -3.0, 14.0, 8.0]]))
    points, reason = D.nearest(simple, [4, 4])
    assert reason == "boundary" and np.allclose(points[0], [2, 4])
    corner = D.Domain(
        disks(), np.array([[-4.0, -12.0, 13.0, 12.0], [-12.0, -4.0, 12.0, 13.0]])
    )
    points, _ = D.nearest(corner, [0, 0])
    assert np.allclose(points[0], [-4, -4])
    lens = D.Domain(np.array([[0.0, 0.0, 5.0], [6.0, 0.0, 5.0]]), np.empty((0, 4)))
    points, _ = D.nearest(lens, [3.0, 13.0])
    assert np.allclose(points[0], [3.0, 4.0])
    assert np.allclose(D.nearest(lens, [-4.0, 0.0])[0][0], [1.0, 0.0])
    assert D.nearest(lens, [3.0, 0.0])[1] == "inside"
    with pytest.raises(ValueError):
        D.nearest(lens, [np.nan, 0])


def test_not_worse_than_a_dense_independent_grid():
    rng = np.random.default_rng(429)
    sample = np.arange(-18, 18.1, 0.25)
    grid = np.stack(np.meshgrid(sample, sample), axis=-1).reshape(-1, 2)
    covered = 0
    for _ in range(21):
        circles = disks()
        circles[1, 0] = rng.uniform(22, 37)
        lower = rng.uniform(-23, 9, (5, 2))
        upper = lower + rng.uniform(3, 27, (5, 2))
        shape = D.Domain(circles, np.column_stack((lower, upper)))
        goal = rng.uniform(-20, 20, 2)
        points, reason = D.nearest(shape, goal)
        allowed = np.ones(len(grid), bool)
        for x, y, r in circles:
            allowed &= np.sum((grid - [x, y]) ** 2, axis=1) <= r**2
        for (x0, y0), (x1, y1) in zip(lower, upper, strict=True):
            x, y = grid.T
            allowed &= ~((x > x0) & (x < x1) & (y > y0) & (y < y1))
        if allowed.any():
            covered += 1
            assert points, reason
            near = np.linalg.norm(grid[allowed] - goal, axis=1).min()
            assert np.linalg.norm(points[0] - goal) <= near + 1e-7
        assert all(shape.contains(x) for x in points)
    assert covered >= 16


def test_excessive_boundaries_produce_no_proposal():
    lower = np.column_stack(
        (np.linspace(-15.0, 0.0, D.MAX_EDGES + 1), np.full(D.MAX_EDGES + 1, -2.0))
    )
    boxes = np.column_stack((lower, lower + [17.0, 6.0]))
    assert D.nearest(D.Domain(disks(), boxes), [0, 0]) == ([], "edge_budget")
    assert D.nearest(D.Domain(disks(), np.tile(boxes, (5, 1))), [0, 0]) == (
        [],
        "box_budget",
    )
    assert D.nearest(D.Domain(disks(), boxes, False), [0, 0]) == ([], "anchor_limit")


@dataclass(frozen=True)
class Command:
    choice: object
    landing: Landing
    frames: int = 5
    proposed: bool = True


def observation(angle=0.35, turn=0.5):
    anchor = np.array([0.48, 0.08, 0.276])
    contact = SimpleNamespace(point=anchor + [0.008, 0.0, 0.0], angle=angle)
    axis = np.array([np.cos(angle), np.sin(angle), 0.0])

    def make(delta):
        return SimpleNamespace(
            anchor=SimpleNamespace(point=anchor + delta * axis), chosen=contact
        )

    poses = tuple((shift, make(shift)) for shift in (0.0, -0.004, 0.007))
    d = Command(
        SimpleNamespace(pick=poses[0][1]), Landing(True, (0.0, 0.0), 0, 1, turn)
    )
    return d, poses


def test_release_box_signs_and_rotation_match_the_original_footprint_check():
    rng = np.random.default_rng(861)
    verified = 0
    for angle in [-2.0, -0.4, 1.2, 2.8]:
        d, poses = observation(angle)
        obs = (
            np.array([[189.0, 110.0], [69.0, -47.0]]) @ C.axes(d) / 1000
            + DESTINATION[:2]
        )
        space = D.domain(d, poses, obs)
        for goal in rng.uniform(-22.0, 22.0, (18, 2)):
            for offset in D.nearest(space, goal)[0][:1]:
                assert C.admissible(d, offset @ C.axes(d) / 1000, poses, obs)
                verified += 1
    assert verified > 20


def test_rejected_boundary_never_overrides_the_original_screen(monkeypatch):
    d, poses = observation(0, 0)
    scene = SimpleNamespace(
        source=d,
        bank=(d,),
        poses=poses,
        obstacles=np.empty((0, 2)),
        actions=np.zeros((6, 4), np.float32),
    )
    calls = []

    def refuse(*args):
        calls.append(args[1])
        return False

    monkeypatch.setattr(C, "admissible", refuse)
    selected = R.choose(scene, [8, 3], None, "projected_geometry")
    assert selected.release == d and selected.route == "fallback"
    assert len(calls) == selected.checked + selected.rechecked == 5
    scene.poses = ()
    assert R.choose(scene, [8, 3], None, "projected_geometry").release == d
    assert len(calls) == 5
    assert not replace(selected, radius_mm=2.0, error_mm=3.1).accepted(True)
    assert replace(selected, radius_mm=2.0, error_mm=3.1).accepted(False)
    with pytest.raises(ValueError):
        selected.accepted(True)
    with pytest.raises(ValueError):
        R.choose(scene, [11, 9], None, "analytic")
