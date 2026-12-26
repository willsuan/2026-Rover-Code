"""Time fixed and bounded support checks on identical measurements."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv
from edge_witness import reader as Y
from grip_recourse.bench import describe, timed
from optical_release.reader import save
from rover_replay.records import canonical, parse, digest

from . import reader, ambiguity as B


def compare(folder, bank, known, n):
    identity, inputs = reader.decode(folder, bank)
    supplied = known["decision"]
    if (
        identity != supplied["packet_sha256"]
        or digest(canonical(supplied) + b"\n") != known["decision_sha256"]
    ):
        raise ValueError("different measurement")

    def fixed():
        return Y.assess(bank.plan, *inputs[1:])

    def bounded():
        return B.assess(*inputs)

    def read_fixed():
        return Y.review(folder, {bank.plan.width: bank.plan})

    def read_bounded():
        return reader.review(folder, bank)

    measured = fixed()
    B.verify(supplied["evidence"], measured, len(bank.plan.pixels))
    methods = (fixed, bounded, read_fixed, read_bounded)
    times = {m.__name__: [] for m in methods}
    for j in range(n + 1):
        i = j % len(methods)
        for method in methods[i:] + methods[:i]:
            record, duration = timed(method)
            expected = supplied if method in (bounded, read_bounded) else measured
            if any(record[k] != expected[k] for k in ("evidence", "withdraw")):
                raise ValueError("timing changed a review")
            if j:
                times[method.__name__].append(duration)
    return {k: describe(v) for k, v in times.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("demo", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    bank = reader.prepare()
    raw = (a.demo / "examples.json").read_bytes()
    examples = parse(raw)["examples"]
    data = dict(
        format="bounded-angular-time-v1",
        scope="synthetic",
        approval=False,
        survey=Y.ISSUED,
        examples=digest(raw),
        timing={
            name: {
                key: compare(a.demo / name / key, bank, entry, 5 if a.quick else 100)
                for key, entry in episode["observations"].items()
            }
            for name, episode in examples.items()
        },
    )
    print(save(a.output, canonical(data) + b"\n", False))


if __name__ == "__main__":
    main()
