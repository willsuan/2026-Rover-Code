"""Regenerate only the parked measurement and requested path for offline review."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import cv2
import numpy as np

from rover_replay.records import digest, seal

from . import drive

DEVELOPMENT = {
    "devA": ("combined", 771941, 256),
    "devB": ("combined", 771961, 256),
}


def resolve(label):
    block, index = label.split("/")
    blocks = {**DEVELOPMENT, **drive.CONDITIONS, **drive.SMOKE}
    if block not in blocks:
        raise ValueError("unknown road block")
    part, seed, count = blocks[block]
    i = int(index)
    if not 0 <= i < count:
        raise ValueError("index outside requested block")
    return part, seed, i


def sample(label):
    part, seed, i = resolve(label)
    c, opt = drive.previous.S.course(seed, part, i)
    origin, pair = drive.previous.stereo.parked(c, opt)
    data = io.BytesIO()
    np.savez_compressed(
        data,
        pair=pair,
        measured=origin,
        route=np.array([c.route.length, c.route.offset, c.route.bow]),
    )
    return data.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    data = sample(args.case)
    if args.verify:
        if args.out.read_bytes() != data:
            raise ValueError("different parked sample")
    else:
        seal(args.out, data)
    print(digest(data))


if __name__ == "__main__":
    main()
