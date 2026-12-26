"""Evaluator-only minimum aperture for any intersection with the support edge."""

from __future__ import annotations

import argparse
from math import atan, degrees
from pathlib import Path
import numpy as np

from grip_depth.pair_review import geometry
from optical_release import instrument as I
from optical_release.reader import save
from rover_replay.records import canonical
from static_witness import field
from table_witness.fixture import surveyed

from .support import NATIVE, WIDE, WIDTHS, NORMALS


def corners(camera, width, *, centers):
    """Intersections in base millimetres of pixel boundaries or extreme centers."""
    _, _, f, rig = geometry(camera)
    edge = (width - int(centers)) / (2 * f)
    angular = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * edge
    rays = np.column_stack((angular, np.ones(4))) @ rig.rotation
    origin = -1000 * rig.rotation.T @ rig.translation
    if np.any(rays[:, 2] >= 0) or origin[2] <= 0:
        raise ValueError("aperture crosses the support horizon")
    return 1000 * I.ORIGIN[:2] + origin[:2] - origin[2] * rays[:, :2] / rays[:, 2, None]


def maximum(points, angle):
    """Exact support in each outward normal over yaw in [-angle, angle]."""
    if not 0 <= angle < np.pi:
        raise ValueError("invalid angular interval")
    a = points @ NORMALS.T
    b = np.column_stack((-points[:, 1], points[:, 0])) @ NORMALS.T
    phase = np.arctan2(b, a)
    theta = np.where(np.abs(phase) <= angle, phase, np.sign(b) * angle)
    # A vector exactly opposite a normal has two equal endpoint maxima.
    theta = np.where((a < 0) & (b == 0), angle, theta)
    return a * np.cos(theta) + b * np.sin(theta), theta


def clearance(camera, width, angle, *, centers=False):
    center, half = field.support()
    bound = NORMALS @ center + np.abs(NORMALS) @ half
    points = corners(camera, width, centers=centers)
    extent, theta = maximum(points, angle)
    gap = bound - extent
    i, j = np.unravel_index(np.argmin(gap), gap.shape)
    return dict(
        width=width,
        minimum_mm=float(gap[i, j]),
        corner=int(i),
        side=int(j),
        yaw_rad=float(theta[i, j]),
    )


def first(camera, angle, centers):
    for width in range(NATIVE, WIDE + 1, 2):
        value = clearance(camera, width, angle, centers=centers)
        if value["minimum_mm"] <= 0:
            return value
    return None


def report():
    eyes = []
    for camera in surveyed():
        f = camera["focal_px"]
        eyes.append(
            dict(
                camera=camera["sensor_id"],
                focal_px=f,
                first={
                    name: {
                        "boundary": first(camera, angle, False),
                        "center": first(camera, angle, True),
                    }
                    for name, angle in (("nominal", 0.0), ("yaw", field.MAX_YAW))
                },
                widths=[
                    dict(
                        **clearance(camera, w, field.MAX_YAW),
                        square_fov_deg=degrees(2 * atan(w / (2 * f))),
                    )
                    for w in WIDTHS
                ],
            )
        )
    return dict(
        format="outer-angle-bound-v1",
        scope="synthetic",
        approval=False,
        yaw_limit_rad=field.MAX_YAW,
        normals=NORMALS.tolist(),
        eyes=eyes,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    result = report()
    print(save(a.output, canonical(result) + b"\n", a.verify))
    for camera in result["eyes"]:
        print(camera["camera"], camera["first"])


if __name__ == "__main__":
    main()
