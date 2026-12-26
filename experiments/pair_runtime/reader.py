"""Bound fused camera rotations in a single offline post-release review."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv

from pose_runtime import reader as Q, rotation
from rover_replay.records import canonical

from .search import Burst


def measure(cameras, depth, bank):
    return Q.measure(cameras, depth, Burst(bank))


def review(folder, marker_mm, bank):
    return Q.review(folder, marker_mm, Burst(bank))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--marker-mm", type=float, nargs=2, required=True, metavar=("X", "Y")
    )
    p.add_argument("--maps", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    cv.setNumThreads(1)
    bank = rotation.Bank.build(args.maps)
    record = review(args.capture, args.marker_mm, bank)
    print(
        record["view"]["status"],
        Q.R.save(args.output, canonical(record) + b"\n", args.verify),
    )


if __name__ == "__main__":
    main()
