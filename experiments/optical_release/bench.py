"""Warm post-transfer review clocks, from decoded observations to marker decision."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import cv2 as cv
from rover_replay.records import canonical, digest

from . import calibrate as C, detector as D, reader as R, score as S, trial as T


def read(index, goal, m, readers, pilot):
    item = T.fixture("matched", index, pilot)
    plan, choice, views = T.approach(item, readers)
    records, collected = T.observe(item, choice, views, ("settled",), True)
    if canonical(records["settled"]) != canonical(m) or plan["marker_mm"] != goal:
        raise ValueError("different receiving window")
    return collected["settled"][2:]


def timing(rows, readers, pilot, limits):
    methods = ("jaw", "optical", "combined")
    elapsed = {k: dict(wall_ms=[], cpu_ms=[]) for k in methods}
    indices = []
    for row in rows:
        m = row["measurements"]["settled"]
        if not m or not m["view"]:
            continue
        goal = row["plan"]["marker_mm"]
        i = row["index"]
        eyes, z = read(i, goal, m, readers, pilot)

        def decide(k):
            if k == "jaw":
                return S.require_jaw("confirmed", D.jaws(**m["slides"]))
            view = D.measure(eyes, z)
            jaw = D.jaws(**m["slides"]) if k == "combined" else None
            status = R.diagnose(goal, view, jaw, limits)["optical_interval"]
            return S.require_jaw(status, jaw) if k == "combined" else status

        if not indices:
            for k in methods:
                decide(k)
        shift = len(indices) % len(methods)
        expected = S.outcome(row, "settled", limits)
        for k in methods[shift:] + methods[:shift]:
            start = perf_counter_ns()
            cpu = process_time_ns()
            status = decide(k)
            elapsed[k]["cpu_ms"].append((process_time_ns() - cpu) / 1e6)
            elapsed[k]["wall_ms"].append((perf_counter_ns() - start) / 1e6)
            method = dict(jaw="jaw", optical="optical_interval", combined=S.PRIMARY)[k]
            if status != expected[method]:
                raise ValueError("camera timing changed a decision")
        indices.append(i)
        if len(indices) == (4 if pilot else 24):
            break
    if not indices:
        raise ValueError("no optical windows")
    return dict(
        indices=indices,
        times={k: {t: S.stats(v) for t, v in q.items()} for k, q in elapsed.items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    b = T.E.Readers.load()
    limits = C.profile(a.root, b, a.pilot)
    rows, manifest = T.load(a.root, "matched", b, a.pilot)
    result = dict(
        format="receiving-camera-timing-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        archive=manifest,
        source=digest(Path(__file__).read_bytes()),
        **timing(rows, b, a.pilot, limits),
    )
    print(
        R.save(a.output, canonical(result) + b"\n", False), result["times"]["combined"]
    )


if __name__ == "__main__":
    main()
