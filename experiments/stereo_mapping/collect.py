"""Extract point supervision from predeclared development routes only."""

from __future__ import annotations

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_odometry import motion
from stereo_odometry.window.source import resolve
from study_io.opencv import serial
from . import memory, rays

ROUTES = {"fit": 21, "dev": 22}
SEED = 31337
GAP_US = 3_000_000
SAMPLES = 2048


def selected(split, index):
    """Keep the demo and a buffer on either side out of the fit, including history."""
    if split not in ROUTES:
        raise ValueError("unknown mapping split")
    return split != "fit" or not (48360 <= index <= 48467)


def extract(root, split):
    checks = serial()
    cv.setRNGSeed(SEED)
    rng = np.random.default_rng(SEED)
    route = resolve(ROUTES[split])
    every = 2 if split == "fit" else 4
    history = None
    previous_us = 0
    rows, intervals = [], []
    for index, t, pair in route.frames(root):
        if not selected(split, index):
            history = None
            continue
        step = None
        if history is not None and t - previous_us <= GAP_US:
            try:
                step = memory.predict(history, pair.left)
            except motion.Lost:
                pass
        if step is not None and (index - route.first) % every == 0:
            features = rays.describe(
                history.pair,
                pair.left,
                step.right_prior,
                step.pose.current_from_previous,
                rng=rng,
                limit=SAMPLES,
            )
            label = pair.right.ravel()[features.indices]
            rows.append(np.column_stack((features.data, label)))
            intervals.append([index, len(label)])
        history = memory.update(pair, step)
        previous_us = t
    values = np.concatenate(rows)
    info = dict(
        split=split,
        section=route.number,
        archive=route.archive,
        columns=list(rays.INPUT),
        samples=SAMPLES,
        seed=SEED,
        intervals=intervals,
        opencv=checks,
    )
    return values, info


def write(folder, values, info):
    buf = BytesIO()
    np.save(buf, values, allow_pickle=False)
    raw = buf.getvalue()
    seal(folder / "points.npy", raw)
    seal(folder / "manifest.json", canonical(dict(info, sha256=digest(raw))))


def read(folder, split):
    info = parse((folder / "manifest.json").read_bytes())
    route = resolve(ROUTES[split])
    raw = (folder / "points.npy").read_bytes()
    if (
        info["sha256"] != digest(raw)
        or info["section"] != route.number
        or info["split"] != split
        or info["archive"] != route.archive
        or info["columns"] != list(rays.INPUT)
    ):
        raise ValueError("changed mapping samples")
    values = np.load(BytesIO(raw), allow_pickle=False)
    count = 0
    last = route.first
    for index, n in info["intervals"]:
        if (
            not last < index <= route.last
            or not selected(split, index)
            or not selected(split, index - 1)
            or not 0 <= n <= SAMPLES
        ):
            raise ValueError("invalid mapping sample group")
        count += n
        last = index
    if (
        not count
        or values.shape != (count, len(rays.INPUT) + 1)
        or values.dtype != np.float32
        or not np.isfinite(values).all()
        or np.any((values[:, -1] < 0) | (values[:, -1] > 255))
    ):
        raise ValueError("invalid mapping supervision")
    return values[:, :-1], values[:, -1], digest(canonical(info))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("split", choices=ROUTES)
    a = p.parse_args()
    values, info = extract(a.root, a.split)
    write(a.directory / a.split, values, info)
    print(a.split, len(values), len(info["intervals"]))


if __name__ == "__main__":
    main()
