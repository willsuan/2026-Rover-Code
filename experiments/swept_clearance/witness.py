"""Look for block intersections if the parked suspension is carried to the goal.

This diagnostic reads physical geometry from a completed visualization replay.
A witness applies only to the frozen articulation. Wheels may climb a block.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse, seal

POSITION_M = 0.08
YAW_RAD = 0.08
RESERVE_M = 0.00002


def rotation(xyzw):
    """Rotate local geometry into its parent frame using display quaternions."""
    q = np.asarray(xyzw, dtype=float)
    if q.shape != (4,) or not np.isclose(np.linalg.norm(q), 1.0, atol=2e-6):
        raise ValueError("expected unit display quaternion")
    x, y, z, w = q / np.linalg.norm(q)
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + 2 * (w * cross + cross @ cross)


def spheres(part, pose):
    """Sample balls wholly inside the displayed cylinder or capsule."""
    r, h, _ = part["size"]
    if min(r, h) <= 0.0:
        raise ValueError("dimensions")
    basis = rotation(pose[3:])
    center = pose[:3] + basis @ part["p"]
    basis = basis @ rotation(part["q"])
    if part["kind"] == "capsule":
        # The capsule is the union of balls centered on its axis.
        t = np.linspace(-h, h, 33)
        return center + t[:, None] * basis[:, 2], r
    if part["kind"] != "cylinder":
        raise ValueError("expected wheel or suspension")
    # Each ball fits inside both end planes and the circular section.
    radius = min(r, h)
    theta = np.arange(32) * (2 * np.pi / 32)
    radial = np.column_stack((np.cos(theta), np.sin(theta))) @ basis[:, :2].T
    rims = [np.zeros((1, 3)), radial * (r - radius) * 0.5, radial * (r - radius)]
    return center + np.vstack(rims), radius


def place(centers, origin, goal):
    """Rigid x, y and heading shift of the mechanism from its resting state."""
    angle = goal[2] - origin[2]
    c, s = np.cos(angle), np.sin(angle)
    points = centers.copy()
    points[:, :2] = goal[:2] + (centers[:, :2] - origin[:2]) @ np.array(
        [[c, s], [-s, c]]
    )
    return points


def upper_distance(points, goal, obstacle, position, yaw):
    """Upper-bound each ball center's distance to a solid world-aligned box.

    Yaw displaces the two coordinates by a bounded amount. Add the position
    tolerance to the signed planar distance at the worst corner of those
    intervals, then combine with the unchanged vertical distance.
    """
    if not 0 <= yaw <= np.pi / 2 or position < 0:
        raise ValueError("tolerance")
    if obstacle["q"] != [0, 0, 0, 1] or obstacle["kind"] != "box":
        raise ValueError("expected axis-aligned obstacle")
    reach = np.abs(points[:, :2] - goal[:2])
    yaw_error = (1 - np.cos(yaw)) * reach + np.sin(yaw) * reach[:, ::-1]
    bounds = np.abs(points - obstacle["p"]) - obstacle["size"]
    planar = bounds[:, :2] + yaw_error
    outside = np.linalg.norm(planar.clip(min=0), axis=1)
    signed = outside + np.minimum(0, planar.max(axis=1))
    return np.hypot(np.maximum(0, signed + position), np.maximum(0, bounds[:, 2]))


def overlaps(course):
    """Return only affirmative witnesses. An empty list is inconclusive."""
    rig = course["fixture"]
    origin = np.asarray(course["survey"]["start"])
    goal = np.asarray(course["request"][-1])
    first = [r["poses"][0] for r in course["runs"]]
    if len(first) != 2 or first[0] != first[1]:
        raise ValueError("expected the same initial articulation")
    parked = np.asarray(first[0]).reshape(len(rig["names"]), 7)
    boxes = [p for p in rig["parts"] if p["body"] == -1]
    if not np.allclose(parked[0, :2], origin[:2], atol=1e-6, rtol=0):
        raise ValueError("different physical origin")
    records = []
    for part in rig["parts"]:
        if part["kind"] not in ("capsule", "cylinder"):
            continue
        centers, r = spheres(part, parked[part["body"]])
        target = place(centers, origin, goal)
        for box in boxes:
            for mode, linear, angular in (
                ("exact", 0.0, 0.0),
                ("tolerance", POSITION_M, YAW_RAD),
            ):
                bound = upper_distance(target, goal, box, linear, angular)
                i = bound.argmin()
                slack = r - float(bound[i]) - RESERVE_M
                if slack > 0:
                    records.append(
                        dict(
                            component=part["id"],
                            kind=part["kind"],
                            obstacle=box["id"],
                            poses=mode,
                            center_at_goal_m=target[i].tolist(),
                            radius_m=r,
                            distance_bound_m=float(bound[i]),
                            slack_m=slack,
                        )
                    )
    return records


def build(data):
    replay = parse(data)
    if replay["format"] != "swept-clearance-view-1" or replay["scope"] != "synthetic":
        raise ValueError("expected swept-clearance replay")
    return dict(
        format="parked-sphere-overlap-1",
        scope="synthetic",
        source=digest(data),
        position_m=POSITION_M,
        yaw_rad=YAW_RAD,
        reserve_m=RESERVE_M,
        cases=[
            dict(id=f"{c['block']}/{c['index']}", witnesses=overlaps(c))
            for c in replay["courses"]
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = canonical(build(args.replay.read_bytes())) + b"\n"
    if args.verify:
        if args.report.read_bytes() != data:
            raise ValueError("different overlap witnesses")
    else:
        seal(args.report, data)
    print(digest(data))


if __name__ == "__main__":
    main()
