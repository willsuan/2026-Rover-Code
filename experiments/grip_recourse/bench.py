"""Measure the complete observed-camera path separately from physics."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import cv2 as cv
import numpy as np
from active_grasp import summary
from rover_replay.records import canonical, digest, seal

from . import trial as T


def timed(f):
    w = perf_counter_ns()
    c = process_time_ns()
    value = f()
    return value, np.array(
        [(process_time_ns() - c) / 1e6, (perf_counter_ns() - w) / 1e6]
    )


def describe(values):
    if len(values) == 0:
        return None
    q = np.quantile(values, [0.5, 0.95], axis=0)
    return dict(n=len(values), cpu_ms=q[:, 0].tolist(), wall_ms=q[:, 1].tolist())


def compare(row, key, views, readers, i):
    snapshot = row["observations"][key]
    if digest(canonical(views[0])) != snapshot["capture"]:
        raise ValueError("different timing input")
    marker = row["marker_mm"]
    calls = (T.R.review, T.R.original) if i % 2 else (T.R.original, T.R.review)
    durations = {}
    for f in calls:
        result, elapsed = timed(lambda: f(views, readers, marker))
        if f is T.R.review:
            if canonical(result.record()) != canonical(snapshot["plan"]):
                raise ValueError("recovery changed during timing")
            durations["recovery"] = elapsed
        else:
            base, primary = result
            command = T.command(primary.release) if primary else None
            if (
                canonical(command) != canonical(snapshot["commands"]["original"])
                or base.reason != snapshot["plan"]["grip"]["outcome"]
            ):
                raise ValueError("baseline changed during timing")
            durations["original"] = elapsed
    return np.stack((durations["original"], durations["recovery"]))


def measure(part, rows, b, pilot):
    samples = {k: [] for k in T.conditions(part)}
    for i in [0, *range(6 if pilot else 30)]:
        pairs = T.cameras(T.fixture(part, i, pilot), part)
        for k, views in pairs.items():
            samples[k].append(compare(rows[i], k, views, b, i))
    groups = {}
    for k, entries in samples.items():
        original, recovery = np.swapaxes(np.stack(entries[1:]), 0, 1)
        use = np.array(
            [
                r["observations"][k]["plan"]["withheld"] is not None
                for r in rows[: len(recovery)]
            ]
        )
        groups[k] = dict(
            original=describe(original),
            recovery=describe(recovery),
            reconsidered=describe(recovery[use]),
            unchanged=describe(recovery[~use]),
            difference={
                f: summary.estimate((recovery - original)[:, i], percent=False)
                for i, f in enumerate(("cpu_ms", "wall_ms"))
            },
        )
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.verify:
        p.error("host measurements vary")
    cv.setNumThreads(1)
    b = T.estimate.Readers.load()
    groups, keys = {}, {}
    for part in ("matched", "appearance", "small"):
        rows, keys[part] = T.load(a.root, part, b, a.pilot)
        groups[part] = measure(part, rows, b, a.pilot)
        print(part, groups[part]["nominal"]["recovery"], flush=True)
    doc = dict(
        format="alternative-contact-timings-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        quantiles=[0.5, 0.95],
        groups=groups,
        archives=keys,
        source=digest(Path(__file__).read_bytes()),
    )
    seal(a.output, canonical(doc) + b"\n")


if __name__ == "__main__":
    main()
