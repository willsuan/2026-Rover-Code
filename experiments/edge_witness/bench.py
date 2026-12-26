"""Time the incremental peripheral check with and without packet decoding."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv
from grip_recourse.bench import timed, describe
from optical_release.reader import save
from rover_replay.records import canonical, digest, parse

from . import reader as Y


def compare(path, plans, known, repeat):
    _, inputs = Y.decode(path, plans)
    result = Y.review(path, plans)
    if (
        digest(canonical(result) + b"\n") != known["decision_sha256"]
        or result != known["measured"]
    ):
        raise ValueError("different recorded result")

    def decoded():
        return Y.assess(*inputs)

    def full():
        return Y.review(path, plans)

    procedures = (decoded, full)
    times = {f.__name__: [] for f in procedures}
    for i in range(repeat + 1):
        for method in procedures[:: 1 if i % 2 else -1]:
            actual, elapsed = timed(method)
            expected = (
                result
                if method is full
                else {k: result[k] for k in ("evidence", "withdraw")}
            )
            if actual != expected:
                raise ValueError("timing changed a peripheral observation")
            if i:
                times[method.__name__].append(elapsed)
    return {k: describe(v) for k, v in times.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("demo", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    _, plans = Y.survey()
    raw = (a.demo / "example.json").read_bytes()
    episode = parse(raw)
    data = dict(
        format="outer-depth-time-v1",
        scope="synthetic",
        approval=False,
        survey=Y.ISSUED,
        example=digest(raw),
        width=episode["width"],
        timing={
            key: compare(a.demo / view["packet"], plans, view, 5 if a.quick else 100)
            for key, view in episode["observations"].items()
        },
    )
    print(save(a.output, canonical(data) + b"\n", False))


if __name__ == "__main__":
    main()
