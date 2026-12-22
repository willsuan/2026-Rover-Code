"""Generate disjoint calibration and fit records for the offline verifier."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from .proposal import propose
from .scene import make, KNOWN, UNSEEN, DISTORTIONS

SPLITS = {
    "fit": (4100000, 720, DISTORTIONS[:4], KNOWN),
    "tune": (4300000, 360, DISTORTIONS[:4], KNOWN),
    "test": (4500000, 450, DISTORTIONS, KNOWN + UNSEEN),
}


def schedule(split, per=None):
    base, n, styles, objects = SPLITS[split]
    if per is not None:
        n = per
    if n % len(objects) != 0 or not 1 <= n <= 5000:
        raise ValueError("use a balanced per-style count")
    rng = np.random.default_rng(base)
    for j, style in enumerate(styles):
        for i, other in enumerate(rng.permutation(objects * (n // len(objects)))):
            yield base + j * 10000 + i, style, str(other)


def pair(job):
    cv.setNumThreads(1)
    seed, style, other = job
    result = []
    for label in ("pick", other):
        view, truth = make(seed, label, style)
        proposal = propose(view)
        good = truth.hit(proposal.pixel)
        xyz = proposal.point_m if proposal.point_m else (0.0, 0.0, 0.0)
        error = np.linalg.norm(np.array(xyz) - truth.center) if good else -1.0
        result.append(
            (
                proposal.patch,
                (
                    seed,
                    style,
                    label,
                    proposal.quality,
                    proposal.score,
                    *list(proposal.pixel or (-1, -1)),
                    good,
                    float(error),
                ),
            )
        )
    return result


DTYPE = [
    ("key", "i8"),
    ("style", "U12"),
    ("label", "U12"),
    ("quality", "U20"),
    ("template", "f8"),
    ("x", "i4"),
    ("y", "i4"),
    ("hit", "?"),
    ("center_distance_m", "f8"),
]


def generate(split, out: Path, workers: int = 1, per=None):
    jobs = list(schedule(split, per))
    started = time.monotonic()
    if out.exists():
        raise FileExistsError(out)
    patches = np.empty((2 * len(jobs), 4, 96, 80), np.uint8)
    rows = np.empty(2 * len(jobs), dtype=DTYPE)
    if not 1 <= workers <= 16:
        raise ValueError("workers")
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        stream = pool.map(pair, jobs, chunksize=12) if pool else map(pair, jobs)
        for i, batch in enumerate(stream):
            for k, (patch, row) in enumerate(batch):
                patches[2 * i + k] = patch
                rows[2 * i + k] = row
            if (i + 1) % 480 == 0:
                print(
                    split,
                    i + 1,
                    "pairs",
                    round(time.monotonic() - started, 1),
                    "s",
                    flush=True,
                )
    finally:
        if pool:
            pool.shutdown()
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("xb") as f:
        np.savez(f, rows=rows, patches=patches, split=split)
    print(
        split,
        len(jobs),
        "pairs",
        rows["hit"].sum(),
        "hits before verification",
        flush=True,
    )


def load(path: Path, expected: str):
    with np.load(path, allow_pickle=False) as z:
        if z["split"].item() != expected:
            raise ValueError("split mismatch")
        rows = z["rows"]
        patches = z["patches"]
    jobs = list(schedule(expected))
    if (
        len(rows) != len(jobs) * 2
        or rows.dtype != np.dtype(DTYPE)
        or patches.shape != (len(rows), 4, 96, 80)
        or patches.dtype != np.uint8
    ):
        raise ValueError("unexpected dataset")
    for i, (key, style, other) in enumerate(jobs):
        for j, label in enumerate(("pick", other)):
            row = rows[2 * i + j]
            if (row["key"], row["style"], row["label"]) != (key, style, label):
                raise ValueError("invalid pair or split")
    return rows, patches


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=SPLITS)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    generate(args.split, args.out, args.workers)
