"""Bound the smallest black area behind foreground geometry over a disk of views."""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np

from optical_release import reader
from rover_replay.records import canonical, digest, parse
from witness_layout.occlusion import black_cells
from .scenes import BOUND, SCOPE, PARTS
from .shadow import Sight

GEOMETRY = "f0b694cbda33277a7826207bd61e808eb97bdfab1c0c9ca89b858109acca3360"
# Geometric fractions, not percentages. The intended 0.25 point gap is a ceiling.
GAP = 0.0002
TIE = 1e-6
RADII = (0, 50, 200)


def rays(boxes, camera, corners, code, shift, resolution=32):
    """Independent area check via segment/slab tests at uniformly sampled ink points."""
    cells = black_cells(code, np.array(corners))
    unit = (np.arange(resolution) + 0.5) / resolution
    x, y = np.meshgrid(unit, unit)
    points = (
        cells[:, 0, None, :]
        + x.reshape(1, -1, 1) * (cells[:, 1] - cells[:, 0])[:, None, :]
        + y.reshape(1, -1, 1) * (cells[:, 3] - cells[:, 0])[:, None, :]
    ).reshape(-1, 3)
    eye = np.add(camera, [*shift, 0])
    covered = np.zeros(len(points), bool)
    for box in boxes:
        axes = np.array(box["axes"])
        half = np.array(box["half"])
        origin = (eye - box["center"]) @ axes
        delta = (points - eye) @ axes
        parallel = delta == 0
        divisor = np.where(parallel, 1.0, delta)
        a = (-half - origin) / divisor
        b = (half - origin) / divisor
        lo = np.maximum(0, np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=1))
        hi = np.minimum(
            np.minimum(1, eye[2] / (eye[2] - points[:, 2])),
            np.where(parallel, np.inf, np.maximum(a, b)).min(axis=1),
        )
        valid = ~(parallel & (np.abs(origin) > half)).any(axis=1)
        covered |= valid & (hi > lo)
    return [int(covered.sum()), len(points)]


def evaluate(row, test):
    inputs = (row["boxes"], test["camera"], test["corners"], test["code"])
    model = Sight.build(*inputs)
    if test["cells"] != 36 - len(model.white):
        raise ValueError("different ink grid")
    selected = (row["request"]["eye"], row["request"]["code"]) == (
        test["eye"],
        test["code"],
    )
    original = row["request"]["shift_mm"] if selected else None
    options = []
    for radius in RADII:
        baseline = next(v for v in test["original"] if v["radius_mm"] == radius)
        seeds = [options[-1]["shift"]] if options else []
        if radius == 50 and original is not None:
            seeds.append(original)
        current = model.optimize(radius, gap=GAP, seeds=seeds)
        minimum = baseline["certified"] / test["cells"]
        if current["upper"] < minimum - 1e-8:
            raise ValueError("an earlier bound was violated")
        if options and current["upper"] > options[-1]["upper"] + 1e-8:
            raise ValueError("a larger disk cannot perform worse")
        current["prior"] = minimum
        current["lower"] = max(minimum, current["lower"])
        if current["lower"] > current["upper"]:
            raise ValueError("inconsistent hidden fractions")
        current["rays"] = rays(*inputs, current["shift"])
        options.append(current)
    # A lower estimate on a larger domain also holds on its subsets.
    for j in (1, 0):
        options[j]["lower"] = max(options[j]["lower"], options[j + 1]["lower"])
        if options[j]["lower"] > options[j]["upper"]:
            raise ValueError("radius order inconsistent")
    return dict(
        part=row["part"],
        index=row["index"],
        eye=test["eye"],
        code=test["code"],
        selected=selected,
        requested=model.fixed(original) if original is not None else None,
        options=options,
    )


def summary(rows):
    result = []
    for j, radius in enumerate(RADII):
        values = [r["options"][j] for r in rows]
        if not values:
            continue

        def counts(key):
            return [sum(v[key] > a + TIE for v in values) for a in (0, 0.1, 0.5, 0.9)]

        result.append(
            dict(
                radius=radius,
                n=len(values),
                lower=counts("lower"),
                upper=counts("upper"),
                prior=counts("prior"),
                mean=[
                    float(np.mean([v[k] for v in values])) for k in ("lower", "upper")
                ],
                largest_gap=max(v["upper"] - v["lower"] for v in values),
                over_budget=sum(v["upper"] - v["lower"] > 0.0025 for v in values),
                maximum_ray_difference=max(
                    abs(v["value"] - v["rays"][0] / v["rays"][1]) for v in values
                ),
                rays=sum(v["rays"][1] for v in values),
                tiles=sum(v["tiles"] for v in values),
                probes=sum(v["probes"] for v in values),
            )
        )
    return result


def build(path):
    raw = path.read_bytes()
    if digest(raw) != GEOMETRY:
        raise ValueError("geometry differs from the frozen snapshots")
    scenes = parse(raw)
    if scenes["bound"] != BOUND:
        raise ValueError("prior changed")
    items = [evaluate(r, t) for r in scenes["items"] for t in r["tests"]]
    by_group = {}
    for part in PARTS:
        by_group[part] = summary([r for r in items if r["part"] == part])
        for total in by_group[part]:
            print(part, total, flush=True)
    return dict(
        **SCOPE,
        format="table-shadow-limit-1",
        geometry=GEOMETRY,
        gap=GAP,
        items=items,
        summary=by_group,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("geometry", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    print(reader.save(a.output, canonical(build(a.geometry)) + b"\n", a.verify))


if __name__ == "__main__":
    main()
