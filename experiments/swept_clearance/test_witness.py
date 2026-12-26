"""Check that a rendered overlap witness survives its claimed transforms."""

import numpy as np
import pytest

from . import witness


def test_quaternion_and_inscribed_spheres():
    angle = np.pi / 4
    part = dict(
        kind="cylinder",
        p=[0.1, 0.0, 0.0],
        q=[np.sin(angle), 0.0, 0.0, np.cos(angle)],
        size=[0.14, 0.045, 0.0],
    )
    pose = np.array([0.5, 0.2, 0.135, 0.0, 0.0, np.sin(angle), np.cos(angle)])
    centers, radius = witness.spheres(part, pose)
    # The tire's disk lies in the world yz plane after these two rotations.
    assert radius == 0.045
    local = centers - [0.5, 0.3, 0.135]
    assert abs(local[:, 0]).max() < 1e-12
    assert np.max(np.linalg.norm(local[:, 1:], axis=1)) + radius == pytest.approx(0.14)
    part.update(kind="capsule", size=[0.025, 0.20, 0.0])
    centers, radius = witness.spheres(part, pose)
    assert radius == 0.025
    np.testing.assert_allclose(centers[[0, -1]], [[0.3, 0.3, 0.135], [0.7, 0.3, 0.135]])


def test_distance_bound_covers_rounded_pose_intervals():
    rng = np.random.default_rng(982913)
    box = dict(kind="box", q=[0, 0, 0, 1], p=[2.6, -0.4, 0.06], size=[0.22, 0.25, 0.06])
    goal = np.array([3.0, 0.05, 0.1])
    centers = rng.uniform([2.2, -0.95, 0.0], [3.1, 0.2, 0.3], (250, 3))
    exact = witness.upper_distance(centers, goal, box, 0.0, 0.0)
    nearest = np.clip(
        centers, np.subtract(box["p"], box["size"]), np.add(box["p"], box["size"])
    )
    np.testing.assert_allclose(exact, np.linalg.norm(centers - nearest, axis=1))
    bound = witness.upper_distance(centers, goal, box, 0.08, 0.08)
    assert np.all(exact <= bound)
    for a in np.linspace(0.0, 2 * np.pi, 20):
        for yaw in (-0.08, 0.0, 0.08):
            state = goal + [0.08 * np.cos(a), 0.08 * np.sin(a), yaw]
            shifted = witness.place(centers, goal, state)
            dist = witness.upper_distance(shifted, goal, box, 0.0, 0.0)
            assert np.all(dist <= bound + 1e-14)


def test_partial_and_robust_intersections_are_distinct():
    box = dict(
        id="box",
        kind="box",
        body=-1,
        q=[0, 0, 0, 1],
        p=[3.0, 0.0, 0.05],
        size=[0.2, 0.2, 0.05],
    )
    wheel = dict(
        id="tire",
        kind="cylinder",
        body=0,
        q=[0, 0, 0, 1],
        p=[0.0, 0.0, 0.0],
        size=[0.045, 0.045, 0.0],
    )
    case = dict(
        fixture=dict(names=["test"], parts=[box, wheel]),
        survey=dict(start=[0.01, 0.0, 0.0]),
        request=[[3.0, 0.0, 0.0]],
        runs=[dict(poses=[[0.01, 0.0, 0.12, 0.0, 0.0, 0.0, 1.0]]) for _ in range(2)],
    )
    robust = witness.overlaps(case)
    assert {r["poses"] for r in robust} == {"exact", "tolerance"}
    assert robust[1]["slack_m"] == pytest.approx(0.025 - witness.RESERVE_M)
    box["p"][0] += 0.2
    assert [r["poses"] for r in witness.overlaps(case)] == ["exact"]
    box["p"][0] += 0.05
    assert not witness.overlaps(case)
    case["runs"][1]["poses"][0][0] -= 0.002
    with pytest.raises(ValueError, match="articulation"):
        witness.overlaps(case)
