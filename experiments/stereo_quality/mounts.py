"""Synthetic mount sweep for ground and marker visibility, without CAD claims."""

from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import numpy as np

from rover_replay.geometry import Pose
from rover_replay.ground import Mount
from .field import BASELINE, Housing, rig


def project(cam, housing, points, poses):
    """Worst pixel margin in either eye for every point of each scenario."""
    forward, left, up = np.moveaxis(points, -1, 0)
    x, y, z = forward[None], left[None], up[None]
    ox, height, angle = (q[:, None, None] for q in poses.T)
    pitch = np.radians(angle)
    a = x - ox
    b = height - z
    depth = np.cos(pitch) * a + np.sin(pitch) * b
    vertical = np.cos(pitch) * b - np.sin(pitch) * a
    cols = np.minimum(cam.cx, cam.width - 1 - cam.cx)
    rows = np.minimum(cam.cy, cam.height - 1 - cam.cy)
    zsafe = np.maximum(depth, 0.01)
    pixels = np.minimum(
        cols - cam.fx * (np.abs(y) + BASELINE / 2) / zsafe,
        rows - cam.fy * np.abs(vertical) / zsafe,
    )
    # x increases along the ray. At the plane of the deck both eyes must see past it.
    fraction = (height - housing.roof_m) / np.maximum(b, 0.001)
    roof_x = ox + fraction * a
    roof_y = np.maximum(np.abs(y) * fraction - np.abs(1 - fraction) * BASELINE / 2, 0.0)
    hidden = (
        (b > 0)
        & (fraction <= 1.0)
        & (roof_x <= housing.nose_m)
        & (roof_y <= housing.half_width_m)
    )
    return np.where(hidden | (depth < 0.20), -9999.0, pixels).min(axis=2)


def scenarios():
    # Ground points sample centers and edges. The target includes the leading
    # corner, full uncertainty strip and the extra partial-cell allowance.
    ground = np.array(
        [
            [
                (x, y, x * g + y * c)
                for x in (0.65, 1.25, 2.15)
                for y in (-0.70, 0.0, 0.70)
            ]
            for g, c in [
                (0.0, 0.0),
                (0.08, 0.0),
                (-0.08, 0.0),
                (0.0, 0.08),
                (0.0, -0.08),
            ]
        ]
    )
    # Front-facing practice panel. Pixel margin alone does not guarantee decoding.
    markers = np.array(
        [
            [(x, dy + off, z + dz) for dy in (-0.10, 0.10) for dz in (-0.10, 0.10)]
            for x in (1.20, 1.55, 2.55, 3.55)
            for z in (0.5, 0.75, 1.0, 1.25, 1.5)
            for off in (-0.18, 0.0, 0.18)
        ]
    )
    return ground, markers


def profiles():
    base = rig()
    return {
        name: replace(base.camera, fx=f, fy=f)
        for name, f in (("wide", 172.0), ("nominal", 218.0), ("narrow", 350.0))
    }


def candidate(name, pose):
    x, h, a = pose
    return Mount(
        profiles()[name],
        Pose(float(x), BASELINE / 2, 0.0),
        float(h),
        float(np.deg2rad(a)),
        0.0,
        "demo-" + name,
    )


def sweep(name):
    cam = profiles()[name]
    body = Housing()
    poses = np.array(
        [
            (x / 100, h / 100, a / 2)
            for x in range(5, 56, 5)
            for h in range(70, 116, 5)
            for a in range(-10, 141)
        ]
    )
    ground, markers = scenarios()

    def score(points):
        return np.vstack(
            [project(cam, body, points, part) for part in np.array_split(poses, 60)]
        )

    g = score(ground)
    p = score(markers)
    gcount = (g >= 4.0).sum(axis=1)
    pcount = (p >= 4.0).sum(axis=1)
    worst = g.min(axis=1)

    def metrics(i):
        return dict(
            pose=poses[i].tolist(),
            ground=int(gcount[i]),
            marker=int(pcount[i]),
            ground_margins=g[i].tolist(),
            min_marker_px=float(p[i].min()),
        )

    top = int(np.lexsort((pcount, worst, gcount))[-1])
    both = (gcount == len(ground)) & (pcount == len(markers))
    frontier = []
    for cnt in range(len(ground) + 1):
        valid = np.flatnonzero(gcount >= cnt)
        if valid.size:
            best = valid[np.lexsort((worst[valid], pcount[valid]))[-1]]
            frontier.append(dict(at_least=cnt, **metrics(best)))
    return dict(
        camera=asdict(cam),
        trials=len(poses),
        ground_cases=len(ground),
        marker_cases=len(markers),
        simultaneous=int(both.sum()),
        all_ground=int((gcount == len(ground)).sum()),
        all_markers=int((pcount == len(markers)).sum()),
        best_ground=metrics(top),
        frontier=frontier,
    )


def compare():
    return dict(
        scope="synthetic-frustum-only",
        baseline_m=BASELINE,
        roof=asdict(Housing()),
        margin_px=4,
        axes=["forward_m", "height_m", "down_deg"],
        lenses={n: sweep(n) for n in profiles()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    report = compare()
    with a.output.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")
    for name, s in report["lenses"].items():
        print(
            name,
            s["trials"],
            s["simultaneous"],
            s["all_ground"],
            s["all_markers"],
            s["best_ground"],
        )
