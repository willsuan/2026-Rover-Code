"""Measure the complete optical review and the extra residual transport."""

from __future__ import annotations
import argparse
from pathlib import Path
import cv2 as cv
from grip_recourse.bench import timed, describe
from optical_release import reader as R
from rover_replay.records import canonical, digest
from . import reader as M, trial as T


def times(rows, b, pilot, limits, distribution):
    methods = ("interval", "both", "residuals")
    durations = {k: [] for k in methods}
    indices = []
    for expected in rows:
        m = expected["measurements"][T.BLIND]
        if not m or not m["view"]:
            continue
        i = expected["index"]
        row, payload = T.evaluate("matched", i, b, pilot, limits, distribution)
        if canonical(row) != canonical(expected):
            raise ValueError("changed clocked input")
        eyes, depth = payload[-2:]
        goal = row["plan"]["marker_mm"]

        def run(method):
            if method == "residuals":
                out = distribution.predict(goal, m["view"], m["jaw"])
                return out["decisions"]["shaft_5"]
            out = M.inspect(
                eyes,
                depth,
                m["slides"],
                goal,
                limits,
                distribution if method == "both" else None,
            )
            if method == "both":
                return out["empirical"]["decisions"]["shaft_5"]
            return T.S.require_jaw(
                out["optical"]["optical_interval"], out["optical"]["closed_then_open"]
            )

        if not indices:
            for method in methods:
                run(method)
        shift = len(indices) % len(methods)
        for k in methods[shift:] + methods[:shift]:
            state, t = timed(lambda: run(k))
            name = "jaw_interval" if k == "interval" else "shaft_5"
            if state != row["review"]["states"][name]:
                raise ValueError("different timed decision")
            durations[k].append(t)
        indices.append(i)
        if len(indices) == (4 if pilot else 24):
            break
    if not indices:
        raise ValueError("no receiving captures")
    return dict(indices=indices, times={k: describe(v) for k, v in durations.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    b = T.O.E.Readers.load()
    limits = R.issued()
    distribution = M.Empirical.issued()
    rows, key = T.load(a.root, "matched", b, a.pilot, limits, distribution)
    data = dict(
        format="receiving-mixture-timing-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        archive=key,
        source=digest(Path(__file__).read_bytes()),
        **times(rows, b, a.pilot, limits, distribution),
    )
    print(R.save(a.output, canonical(data) + b"\n", False), data["times"])


if __name__ == "__main__":
    main()
