"""Geometric audit of edge visibility and projected landmark ambiguity.

Evaluator only. The static-depth reader never receives the true bench size.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

from grip_depth.pair_review import geometry
from optical_release import instrument as I
from optical_release.reader import save
from rover_replay.manip.gripper import fixture_xml
from rover_replay.records import canonical
from servo_witness.fixture import rotation
from table_witness import fixture as bench

MAX_YAW = 0.020


def support():
    xml = fixture_xml(tuple(I.ORIGIN), 0.0, 0.18, 0.024, 0.8, 0.002, tool=True)
    table = ET.fromstring(xml).find("worldbody/geom[@name='table']")
    if table.attrib["type"] != "box":
        raise ValueError("expected a rectangular table")
    center = 1000 * np.fromstring(table.attrib["pos"], sep=" ")
    half = 1000 * np.fromstring(table.attrib["size"], sep=" ")
    if not np.isclose(center[2] + half[2], 1000 * I.ORIGIN[2]):
        raise ValueError("unknown support height")
    return center[:2], half[:2]


def corners(camera):
    _, _, f, rig = geometry(camera)
    origin = -1000 * rig.rotation.T @ rig.translation
    # Pixel edges of the 160x160 depth image and the 640x640 auxiliary
    # image cover identical angles because their focal lengths scale by four.
    box = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * 80 / f
    rays = np.column_stack((box, np.ones(4))) @ rig.rotation
    if origin[2] <= 0 or np.any(rays[:, 2] >= 0):
        raise ValueError("view is not wholly below the horizon")
    xy = origin[:2] - origin[2] * rays[:, :2] / rays[:, 2, None]
    return xy + 1000 * I.ORIGIN[:2]


def projections(camera, yaw):
    # A non-planar sample of potential obstacle points in table coordinates.
    sample = np.array(
        list(product((-140.0, 0.0, 135.0), (-70.0, 50.0, 160.0), (0.0, 25.0, 60.0)))
    )
    plus = rotation(yaw)
    minus = rotation(-yaw)
    changed = bench.shift(camera, plus)

    def project(c, delta):
        v = np.column_stack((delta.apply(sample[:, :2]), sample[:, 2]))
        # Return [column, row, axial depth in mm].
        return np.column_stack(
            (
                bench.project(c, v),
                (v @ np.asarray(c["rotation"]).T)[:, 2] + 1000 * c["translation_m"][2],
            )
        )

    fixed = rotation(0.0)
    moved_together = project(changed, plus) - project(camera, fixed)
    moved_apart = project(changed, fixed) - project(camera, minus)
    errors = np.vstack((moved_together, moved_apart))
    return dict(
        yaw_rad=yaw,
        maximum_pixel=float(abs(errors[:, :2]).max()),
        maximum_axial_mm=float(abs(errors[:, 2]).max()),
    )


def geometry_audit():
    center, half = support()
    eyes = []
    for c in bench.surveyed():
        xy = corners(c)
        clearance = np.min(half - np.abs(xy - center), axis=1)
        motion = 2 * np.linalg.norm(xy, axis=1) * np.sin(MAX_YAW / 2)
        eyes.append(
            dict(
                camera=c["sensor_id"],
                corners_base_mm=xy.tolist(),
                margin_mm=clearance.tolist(),
                motion_limit_mm=motion.tolist(),
                minimum_margin_mm=float((clearance - motion).min()),
                projections=[
                    projections(c, a) for a in (-MAX_YAW, -0.015, 0.015, MAX_YAW)
                ],
            )
        )
    return dict(
        format="static-field-geometry-v1",
        scope="synthetic",
        approval=False,
        table_center_base_mm=center.tolist(),
        half_width_mm=half.tolist(),
        max_yaw_rad=MAX_YAW,
        eyes=eyes,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    data = geometry_audit()
    print(save(a.output, canonical(data) + b"\n", a.verify))
    for eye in data["eyes"]:
        print(
            eye["camera"],
            eye["minimum_margin_mm"],
            max(v["maximum_pixel"] for v in eye["projections"]),
            max(v["maximum_axial_mm"] for v in eye["projections"]),
        )


if __name__ == "__main__":
    main()
