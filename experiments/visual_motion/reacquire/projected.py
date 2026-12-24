"""One additional geometric control for the fixed camera-recovery experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from rover_replay.records import digest
from study_io import blocks
from . import drive as D

PARTS = tuple(k for k in D.PARTS if k != "test")


def store(root, part, suite, native=True):
    if part not in PARTS:
        raise ValueError("unexpected geometric condition")
    original = D.store(root, part, "spectral", suite, native)
    recipe = dict(
        original.recipe,
        arm="projected",
        method="projected",
        supplement=digest(Path(__file__).read_bytes()),
    )
    return blocks.Archive(root / "projected" / part, recipe, D.validate)


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "previous", "weights", "root"):
        p.add_argument(name, type=Path)
    p.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    for name in ("pilot", "portable", "verify"):
        p.add_argument("--" + name, action="store_true")
    a = p.parse_args()
    suite = D.Setup.open(a.folder, a.previous, a.weights, a.pilot)
    bank = D.S.setup(not a.portable)
    for part in a.parts:
        repo = store(a.root, part, suite, not a.portable)
        key = repo.publish(
            lambda i: D.produce(repo.recipe, bank, suite, i),
            verify=a.verify,
            progress=lambda n, t: print(
                "projected", part, n, repo.recipe["groups"], round(t, 2), flush=True
            ),
        )
        print(part, key, flush=True)


if __name__ == "__main__":
    main()
