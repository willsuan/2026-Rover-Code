"""Paired, stationary observations for a separate tool-head identity experiment.

The fit and tuning partitions include previously studied wedge and notched
tools. Fork and three new shapes remain excluded from both partitions.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from dataclasses import dataclass
import io
import time

import cv2 as cv
import numpy as np

from rover_replay.clock import Stamp
from rover_replay.records import canonical, seal, digest
from .scene import calibration, DISTORTIONS, Look, sequence, View, Rig, KNOWN
from .proposal import propose, Candidate
from .burst import Exposure, fuse

LOOKS = (Look(0.625, 0.26, -1.38), Look(0.68, 0.08, 1.42))
TRAIN_TOOLS = (*KNOWN, "notched", "taper")
HELD_TOOLS = ("fork", "offset_mallet", "hoe", "crossbar")
PARTITIONS = {
    "fit": (29100000, 600),
    "tune": (29300000, 240),
    "validation": (29500000, 160),
}
SHAPE = (2, 4, 40, 80)


@dataclass(frozen=True)
class Snapshot:
    image: View
    rig: Rig
    candidate: Candidate
    index: int


def observe(frames, now, epoch, rig, calibration_id, index, *, registered=False):
    image = fuse(frames, now, epoch, calibration_id)
    if registered:
        from .register import register

        return Snapshot(image, rig, register(image, rig), index)
    return Snapshot(image, rig, propose(image), index)


def capture(seed, label, style, index, cover, *, registered=False, barriers=None):
    """Renderer-only adapter. Keep the answer key on the evaluator's side."""
    look = LOOKS[index]
    frames, truth = sequence(
        seed,
        label,
        style,
        look=look,
        sample=1 + index * 8,
        count=5,
        cover=cover,
        barriers=barriers,
    )
    key = f"static-{index}"
    exposures = tuple(
        Exposure(Stamp(1, j * 20, 1), j + 1, key, True, v) for j, v in enumerate(frames)
    )
    observed = observe(
        exposures,
        90,
        1,
        calibration(seed, style, look=look),
        key,
        index,
        registered=registered,
    )
    return observed, truth


def extract(pair):
    if len(pair) != 2 or {obs.index for obs in pair} != {0, 1}:
        raise ValueError("two distinct calibrated views required")
    if any(x.candidate.pixel is None for x in pair):
        return None
    return np.stack([x.candidate.patch[:, :40, :] for x in pair])


def schedule(split, per=None):
    start, n = PARTITIONS[split]
    n = n if per is None else per
    if type(n) is not int or not 8 <= n <= 2000 or n % 8:
        raise ValueError("use a balanced multiple of eight")
    rng = np.random.default_rng(start)
    jobs = []
    for j, style in enumerate(DISTORTIONS):
        order = rng.permutation(TRAIN_TOOLS * (n // 8))
        for i, name in enumerate(order):
            # Both members share lighting, background, position and intrinsics.
            seed = start + j * 10000 + i
            cover = bool(rng.random() < 0.28)
            for label in ("pick", str(name)):
                jobs.append((seed, style, label, cover))
    return jobs


def example(args):
    seed, style, label, cover = args
    pair = [capture(seed, label, style, k, cover)[0] for k in range(2)]
    return extract(pair)


def init():
    cv.setNumThreads(1)


def build(split, folder, workers):
    jobs = schedule(split)
    start = time.perf_counter()
    valid = []
    examples = np.zeros((len(jobs), *SHAPE), np.uint8)
    with ProcessPoolExecutor(max_workers=workers, initializer=init) as executor:
        for i, patch in enumerate(executor.map(example, jobs, chunksize=3)):
            if patch is not None:
                examples[len(valid)] = patch
                valid.append(i)
            if (i + 1) % 500 == 0:
                print(split, i + 1, len(valid), flush=True)
    buf = io.BytesIO()
    np.savez(
        buf,
        x=examples[: len(valid)],
        job=np.array(valid, dtype=np.int32),
        target=np.array([jobs[i][2] == "pick" for i in valid], np.uint8),
    )
    raw = buf.getvalue()
    info = dict(
        split=split,
        start_seed=jobs[0][0],
        scheduled=len(jobs),
        retained=len(valid),
        positives=sum(jobs[i][2] == "pick" for i in valid),
        scope="synthetic-head",
        opencv=cv.__version__,
        numpy=np.__version__,
        sha256=digest(raw),
        shape=list(SHAPE),
    )
    seal(folder / (split + ".npz"), raw)
    seal(folder / (split + ".json"), canonical(info) + b"\n")
    print(
        canonical(dict(info, seconds=time.perf_counter() - start)).decode(), flush=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--splits", nargs="+", choices=tuple(PARTITIONS), default=tuple(PARTITIONS)
    )
    args = p.parse_args()
    if not 1 <= args.workers <= 12:
        p.error("workers")
    for split in args.splits:
        build(split, args.folder, args.workers)


if __name__ == "__main__":
    main()
