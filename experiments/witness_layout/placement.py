"""Choose two witness centers from geometric table visibility in pilot frames."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from itertools import product
from math import dist
from pathlib import Path

import cv2 as cv
import numpy as np
from grip_depth.pair_review import geometry
from optical_release import reader as R
from release_reference import trial as prior, fixture as F
from rover_replay.records import canonical, digest
from table_witness import measure as M, fixture as plate

NATIVE = tuple(M.SURVEY[k] for k in M.WITNESS)
SEPARATION = dist(*NATIVE)
HALF = 0.5 * M.SIDE_MM + 5.0
CORNERS = HALF * np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])
MARGIN = 4.0


def eligible(center):
    xy = CORNERS + center
    if np.linalg.norm(xy, axis=1).max() > M.DISK_MM:
        return False
    return all(
        max(abs(np.subtract(center, M.SURVEY[i]))) >= HALF + M.SIDE_MM / 2 + 10
        for i in M.PLATE
    )


def grid():
    points = set(NATIVE)
    for x, y, sign in product(range(40, 181, 20), range(-180, 181, 20), (-1, 1)):
        if eligible((sign * x, y)):
            points.add((sign * x, y))
    return sorted(points)


def polygon(camera, center):
    xy = np.column_stack((CORNERS + center, np.zeros(4)))
    uv = plate.project(camera, xy)
    if uv.min() < MARGIN or uv.max() > M.SIZE - 1 - MARGIN:
        return None
    lo = np.floor(uv.min(0)).astype(int)
    hi = np.ceil(uv.max(0)).astype(int)
    mask = np.zeros(tuple((hi - lo + 1)[::-1]), np.uint8)
    cv.fillConvexPoly(mask, np.rint(uv - lo).astype(np.int32), 1)
    v, u = np.nonzero(mask)
    return (v + lo[1]) * M.SIZE + u + lo[0]


@dataclass(frozen=True)
class Candidate:
    xy: tuple
    clear: int
    blocked: float
    clearance: float

    def record(self):
        return dict(
            center_mm=list(self.xy),
            unobstructed=int(self.clear.bit_count()),
            blocked_sum=self.blocked,
            minimum_px=self.clearance,
        )


def score(points, cameras, frames):
    """Only binary visibility, camera geometry and the fixed grid are available."""
    if len(cameras) != 2 or not frames:
        raise ValueError("two surveyed eyes and pilot frames required")
    pixels = {p: tuple(polygon(c, p) for c in cameras) for p in points}
    support = {p: 0 for p, v in pixels.items() if all(a is not None for a in v)}
    blocked = dict.fromkeys(support, 0.0)
    minimum = dict.fromkeys(support, float(M.SIZE))
    for i, views in enumerate(frames):
        if len(views) != 2 or any(
            image.shape != (M.SIZE, M.SIZE) or image.dtype != bool for image in views
        ):
            raise ValueError("expected only binary table visibility")
        fields = []
        for image in views:
            padded = np.pad(image.astype(np.uint8), 1)
            distances = cv.distanceTransform(padded, cv.DIST_L2, cv.DIST_MASK_PRECISE)
            fields.append(distances[1:-1, 1:-1].ravel())
        for p in support:
            values = [field[idx] for field, idx in zip(fields, pixels[p], strict=True)]
            low = min(float(z.min()) for z in values)
            if low > 0:
                support[p] |= 1 << i
            minimum[p] = min(minimum[p], low)
            blocked[p] += sum(float((z == 0).mean()) for z in values)
    return [Candidate(p, support[p], blocked[p], minimum[p]) for p in support]


def pair(a, b):
    return dict(
        centers_mm=[list(a.xy), list(b.xy)],
        unobstructed=(a.clear & b.clear).bit_count(),
        blocked_sum=a.blocked + b.blocked,
        minimum_px=min(a.clearance, b.clearance),
        separation_mm=dist(a.xy, b.xy),
    )


def best(candidates):
    pairs = [
        pair(a, b)
        for a in candidates
        for b in candidates
        if a.xy[0] < 0 < b.xy[0] and dist(a.xy, b.xy) >= SEPARATION
    ]
    index = {v.xy: v for v in candidates}
    if not pairs or not all(k in index for k in NATIVE):
        raise ValueError("native control or compatible positions missing")
    result = min(
        pairs,
        key=lambda x: (
            -x["unobstructed"],
            x["blocked_sum"],
            -x["minimum_px"],
            -x["separation_mm"],
            x["centers_mm"],
        ),
    )
    return result, pair(*(index[k] for k in NATIVE)), len(pairs)


def optics(cameras):
    values = []
    for c in cameras:
        _, _, f, rig = geometry(c)
        values.append(
            dict(
                focal_px=f,
                rotation=rig.rotation.tolist(),
                translation=rig.translation.tolist(),
            )
        )
    return digest(canonical(values))


def observations():
    b = prior.O.E.Readers.load()
    reference = plate.surveyed()
    key = optics(reference)
    frames = []
    held = []
    receipts = []
    for part in ("matched", "appearance"):
        for i in range(12):
            item = prior.fixture(part, i, True)
            _, choice, views = prior.O.approach(item, b)
            if not choice:
                held.append(item.seed)
                continue
            run = prior.I.launch(item, choice.release)
            obs = prior.T.follow(run, item.seed)
            if len(obs.window) != prior.I.WINDOW:
                held.append(item.seed)
                continue
            cameras = views[0]["cameras"]
            if optics(cameras) != key:
                raise ValueError("different pilot lens")
            layers = [F.layer(run.sim, obs.window[-1][1], c).tabletop for c in cameras]
            frames.append(layers)
            receipts.append(
                dict(seed=item.seed, visibility=[digest(v.tobytes()) for v in layers])
            )
    return (
        reference,
        frames,
        dict(optics=key, starts=24, unobserved=held, windows=receipts),
    )


def fit():
    cameras, frames, records = observations()
    candidates = score(grid(), cameras, frames)
    chosen, native, count = best(candidates)
    report = dict(
        format="witness-visibility-grid-v1",
        scope="synthetic",
        approval=False,
        origin=records,
        candidates=[v.record() for v in candidates],
        pairs=count,
        native=native,
        chosen=chosen,
    )
    layout = dict(
        format="witness-positions-v1",
        source="synthetic-pilot",
        approval=False,
        layout=M.LAYOUT,
        ids=list(M.WITNESS),
        chosen=chosen,
        native=native,
        grid=digest(canonical(report) + b"\n"),
        algorithm=digest(Path(__file__).read_bytes()),
        renderer=digest(Path(F.scalar.__file__).read_bytes()),
    )
    return report, layout


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    report, layout = fit()
    print(layout["native"], layout["chosen"], report["pairs"])
    print(R.save(a.output / "grid.json", canonical(report) + b"\n", a.verify))
    print(R.save(a.output / "layout.json", canonical(layout) + b"\n", a.verify))


if __name__ == "__main__":
    main()
