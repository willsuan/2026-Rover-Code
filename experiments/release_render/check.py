"""Check scalar ray distances against projected oriented boxes in the pilot."""

from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path

import cv2 as cv
import mujoco as mj
import numpy as np
from optical_release import instrument as I, reader as R
from release_reference import trial as T, rays
from rover_replay.records import canonical, digest

TOLERANCE = 1e-8


def nearest_box(model, snapshot, origin, unit):
    """Analytic positive intersections. All cameras must be outside all boxes."""
    values = np.full(len(unit), np.inf)
    for gid in np.flatnonzero(model.geom_type == int(mj.mjtGeom.mjGEOM_BOX)):
        rotation = snapshot.geom_xmat[gid].reshape(3, 3)
        eye = (origin - snapshot.geom_xpos[gid]) @ rotation
        size = model.geom_size[gid]
        if np.all(np.abs(eye) <= size):
            raise ValueError("camera in box")
        local = unit @ rotation
        axis = np.abs(local) < 1e-13
        denominator = np.where(axis, 1.0, local)
        a = (-size - eye) / denominator
        b = (size - eye) / denominator
        near = np.where(axis, -np.inf, np.minimum(a, b)).max(axis=1)
        far = np.where(axis, np.inf, np.maximum(a, b)).min(axis=1)
        allowed = ~np.any(axis & (np.abs(eye) > size), axis=1)
        hit = (far >= near) & (near > 0) & allowed
        values[hit] = np.minimum(values[hit], near[hit])
    return values


def compare(model, snapshot, camera):
    origin, vector, norm = I.rays(camera)
    direction = vector.reshape(-1, 3)
    true = nearest_box(model, snapshot, origin, direction)
    scalar, labels = rays.cast(model, snapshot, origin, direction)
    bulk = np.empty_like(scalar)
    parts = np.empty_like(labels)
    mj.mj_multiRay(
        model, snapshot, origin, vector, None, 1, -1, parts, bulk, len(norm), 3.0
    )
    is_box = (labels >= 0) & (model.geom_type[labels] == int(mj.mjtGeom.mjGEOM_BOX))
    errors = np.abs(scalar[is_box] - true[is_box])
    if np.any((np.where(scalar < 0, np.inf, scalar) > true + TOLERANCE)) or np.any(
        errors > TOLERANCE
    ):
        raise ValueError("scalar ray disagrees with analytic box intersection")
    different = (np.abs(scalar - bulk) > TOLERANCE) | (labels != parts)
    by = Counter()
    for i in np.flatnonzero(different):
        name = (model.geom(labels[i]).name or "other") if labels[i] >= 0 else "absent"
        by[name] += 1
    return dict(
        pixels=len(norm),
        boxes=int(is_box.sum()),
        max_m=float(errors.max(initial=0)),
        different=int(different.sum()),
        by_surface=dict(by),
        bulk_behind_box=int(
            (np.where(bulk < 0, np.inf, bulk) > true + TOLERANCE).sum()
        ),
    )


def run():
    b = T.O.E.Readers.load()
    rows = []
    by = Counter()
    for part in ("matched", "appearance"):
        for i in range(12):
            item = T.fixture(part, i, True)
            _, choice, views = T.O.approach(item, b)
            if choice is None:
                continue
            run = I.launch(item, choice.release)
            obs = T.T.follow(run, item.seed)
            if len(obs.window) != I.WINDOW:
                continue
            snapshot = obs.window[-1][1]
            for eye, camera in enumerate(views[0]["cameras"]):
                itemized = compare(run.sim.model, snapshot, camera)
                by.update(itemized["by_surface"])
                rows.append(dict(part=part, index=i, eye=eye, **itemized))
    keys = ("pixels", "boxes", "different", "bulk_behind_box")
    return dict(
        format="receiving-ray-check-v1",
        scope="synthetic",
        approval=False,
        pilot=True,
        source=digest(Path(__file__).read_bytes()),
        renderer=digest(Path(rays.__file__).read_bytes()),
        tolerance_m=TOLERANCE,
        rows=rows,
        totals={k: sum(r[k] for r in rows) for k in keys},
        max_m=max(v["max_m"] for v in rows),
        by_surface=dict(by),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    data = run()
    print(data["totals"], data["by_surface"], data["max_m"])
    print(R.save(a.output, canonical(data) + b"\n", a.verify))


if __name__ == "__main__":
    main()
