"""Post-hoc sufficient bounds on continuous ink visibility under lens translation."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import numpy as np

from grip_depth.pair_review import geometry
from optical_release import reader as R
from rover_replay.records import canonical, digest
from table_witness import fixture as base
from . import trial as T, score

RADII = (0, 25, 50, 100, 200)
EPS = 1e-8  # metres of inward margin


def certificates(polygons, eye, center, axes, half, radius, table):
    """One interval per convex quadrilateral. Every length here is in metres."""
    vertices = np.asarray(polygons, float)
    if (
        vertices.ndim != 3
        or vertices.shape[1:] != (4, 3)
        or not np.isfinite(vertices).all()
        or not np.isfinite(eye).all()
        or np.max(vertices[:, :, 2]) >= eye[2]
        or radius < 0
        or not np.isfinite(radius)
        or not np.allclose(axes.T @ axes, np.eye(3), rtol=0, atol=1e-8)
    ):
        raise ValueError("invalid visibility geometry")
    start = (vertices - center) @ axes
    direction = (eye - vertices) @ axes
    spread = radius * np.linalg.norm(axes[:2, :], axis=0)
    d = np.concatenate((direction + spread, -direction + spread), axis=-1)
    gap = np.concatenate((half - start, half + start), axis=-1) - EPS
    ratio = np.divide(gap, d, where=d != 0, out=np.zeros_like(d))
    lower = np.where(d < 0, ratio, -np.inf).max(axis=(1, 2))
    upper = np.where(d > 0, ratio, np.inf).min(axis=(1, 2))
    above = ((table + EPS - vertices[:, :, 2]) / (eye[2] - vertices[:, :, 2])).max(
        axis=1
    )
    low = np.maximum(np.maximum(lower, above), 0)
    high = np.minimum(upper, 1)
    valid = (high > low) & np.all((d != 0) | (gap > 0), axis=(1, 2))
    t = np.where(valid, 0.5 * (low + high), 0)[:, None, None]
    checked = np.abs(start + t * direction) + t * spread
    if np.any(checked[valid] >= half) or np.any(
        (vertices + (eye - vertices) * t)[valid][:, :, 2] <= table
    ):
        raise ValueError("invalid occlusion interval")
    return valid


def black_cells(code, corners):
    image = base.marker(code)
    colors = image.reshape(6, image.shape[0] // 6, 6, image.shape[1] // 6)
    if not np.array_equal(colors.min(axis=(1, 3)), colors.max(axis=(1, 3))):
        raise ValueError("printed grid is not uniform")
    j, i = np.nonzero(colors[:, 0, :, 0] == 0)
    offset = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    coords = (np.column_stack((i, j))[:, None, :] + offset) / 6
    return (
        corners[0]
        + coords[:, :, :1] * (corners[1] - corners[0])
        + coords[:, :, 1:] * (corners[3] - corners[0])
    )


def bound(entry, sim, snapshot, camera, marks):
    _, _, _, rig = geometry(camera)
    eye = T.I.ORIGIN - rig.rotation.T @ rig.translation
    code = entry["code"]
    corners = T.I.ORIGIN + marks[code] * 0.001
    cells = black_cells(code, corners)
    polygons = np.concatenate((corners[None, :, :], cells), axis=0)
    candidates = sorted((*sim.parts, *sim.obstacles))
    values = []
    for radius in RADII:
        mask = np.zeros(len(polygons), bool)
        boxes = []
        for index in candidates:
            v = certificates(
                polygons,
                eye,
                snapshot.geom_xpos[index],
                snapshot.geom_xmat[index].reshape(3, 3),
                sim.model.geom_size[index],
                radius * 0.001,
                T.I.ORIGIN[2],
            )
            if v.any():
                boxes.append(sim.model.geom(index).name)
            mask |= v
        if mask[0] and not mask.all():
            raise ValueError("whole square certificate inconsistent with cells")
        values.append(
            dict(
                radius_mm=radius,
                whole=bool(mask[0]),
                certified=int(mask[1:].sum()),
                boxes=boxes,
            )
        )
    if any(
        a["certified"] < b["certified"] or (b["whole"] and not a["whole"])
        for a, b in zip(values, values[1:])
    ):
        raise ValueError("visibility bound lost monotonicity")
    return dict(eye=entry["eye"], code=code, cells=len(cells), bounds=values)


def replay(row, part, b, pilot):
    item = T.scene(part, row["index"], pilot)
    plan, choice, views = T.O.approach(item, b)
    read = row["measurements"][T.RAW]
    if (
        asdict(item) != row["scene"]
        or canonical(plan) != canonical(row["plan"])
        or not choice
    ):
        raise ValueError("changed optical command")
    run = T.I.launch(item, choice.release)
    obs = T.prior.T.follow(run, item.seed)
    if (
        digest(canonical(run.result)) != read["transfer"]
        or digest(canonical(run.witness)) != read["witness"]
        or obs.timestamps() != read["timestamps"]
        or T.I.labels(run, obs, plan["marker_mm"]) != read["truth"]
    ):
        raise ValueError("different release geometry")
    cameras = views[0]["cameras"]
    marks = T.fixture.locations(item.seed, "nominal", T.P.NATIVE)
    return [
        bound(v, run.sim, obs.window[-1][1], cameras[v["eye"]], marks)
        for v in row["hidden"]["native"]
    ]


def group(rows, part, b, pilot):
    settled = []
    stopped = []
    records = []
    for r in rows:
        read = r["measurements"][T.RAW]
        if not read or not read["view"]:
            continue
        if read["truth"] and read["truth"]["settled"]:
            settled.append(r)
            if r["hidden"]["native"]:
                records.append(
                    dict(index=r["index"], measurements=replay(r, part, b, pilot))
                )
        else:
            stopped.append(r)
    data = [v for d in records for v in d["measurements"]]
    profiles = []
    for j, radius in enumerate(RADII):
        column = [v["bounds"][j] for v in data]
        profiles.append(
            dict(
                radius_mm=radius,
                whole=sum(v["whole"] for v in column),
                certified_cells=sum(v["certified"] for v in column),
                any_cell=sum(v["certified"] > 0 for v in column),
                surfaces=dict(Counter(box for v in column for box in v["boxes"])),
            )
        )

    def additional(eligible):
        if not eligible:
            return None
        current = score.additional([dict(r, index=i) for i, r in enumerate(eligible)])
        for key in ("recovered", "regressed"):
            current[key] = [eligible[i]["index"] for i in current[key]]
        return current

    return dict(
        starts=len(rows),
        settled=len(settled),
        other_windows=[r["index"] for r in stopped],
        hidden=score.occlusion(settled, "native"),
        fixed_vs_shifted={
            k: additional(group)
            for k, group in (("settled", settled), ("other", stopped))
        },
        tested=len(data),
        black_cells=sum(v["cells"] for v in data),
        summary=profiles,
        records=records,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.O.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    cv.setNumThreads(1)
    b = T.O.E.Readers.load()
    profile = T.A.Profile.issued()
    _, key = T.layouts()
    groups = {}
    archives = {}
    for part in T.SIZES:
        rows, archives[part] = T.load(a.root, part, b, a.pilot, profile, key)
        groups[part] = group(rows, part, b, a.pilot)
        print(part, groups[part]["tested"], groups[part]["summary"][2])
    result = dict(
        format="stationary-ink-bound-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        post_hoc=True,
        groups=groups,
        archives=archives,
        analysis=digest(Path(__file__).read_bytes()),
    )
    print(R.save(a.output, canonical(result) + b"\n", a.verify))


if __name__ == "__main__":
    main()
