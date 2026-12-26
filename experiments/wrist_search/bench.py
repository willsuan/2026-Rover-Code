"""Time complete camera review and separate triggered wrist search on one thread."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from active_grasp import summary
from grip_recourse.bench import timed, describe
from rover_replay.records import canonical, digest, seal

from . import reader as R, trial as T

METHODS = ("fixed", "coarse", "fine", "guarded")


def once(row, part, index, b, pilot):
    views = T.calibrate.unpack(T.fixture(part, index, pilot))
    if digest(canonical(views[0])) != row["evidence"]["capture"]:
        raise ValueError("different timing source")
    q = row["evidence"]["marker_mm"]
    scene, prepare = timed(lambda: R.E.observe(*views, b))
    values = {}
    shift = index % len(METHODS)
    for method in METHODS[shift:] + METHODS[:shift]:
        (_, calls), choice = timed(lambda: R.review(scene, q, b.model, (method,)))
        answer = calls[method]
        expected = T.option(row, method)
        if (answer is None) != (expected is None):
            raise ValueError("different wrist refusal")
        if answer:
            record = answer.record()
            if any(
                record[k] != expected[k]
                for k in ("turn", "landing", "chosen_mm", "error_mm", "radius_mm")
            ):
                raise ValueError("different timed command")
        values[method] = choice
    return prepare, values


def measure(rows, part, b, pilot):
    n = 6 if pilot else 30
    active = [i for i, r in enumerate(rows) if T.events(r, "fixed")["triggered"]]
    once(rows[active[0] if active else 0], part, active[0] if active else 0, b, pilot)
    durations = {k: [] for k in METHODS}
    searched = {k: [] for k in METHODS}
    for i in sorted(set(range(n)).union(active)):
        prepare, choices = once(rows[i], part, i, b, pilot)
        for k, value in choices.items():
            if i < n:
                durations[k].append(prepare + value)
            if i in active:
                searched[k].append(value)
    delta = np.subtract(durations["guarded"], durations["fixed"])
    return dict(
        all_starts={k: describe(v) for k, v in durations.items()},
        triggered_choice={k: describe(v) for k, v in searched.items()},
        guarded_minus_fixed={
            k: summary.estimate(delta[:, i], percent=False)
            for i, k in enumerate(("cpu_ms", "wall_ms"))
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    b = R.E.Readers.load()
    groups = {}
    archives = {}
    for part in ("matched", "appearance"):
        rows, archives[part] = T.load(a.root, part, b, a.pilot)
        groups[part] = measure(rows, part, b, a.pilot)
        print(part, groups[part]["all_starts"]["guarded"])
    data = dict(
        format="free-heading-benchmark-v1",
        approval=False,
        scope="synthetic",
        pilot=a.pilot,
        groups=groups,
        archives=archives,
        source=digest(Path(__file__).read_bytes()),
    )
    seal(a.output, canonical(data) + b"\n")


if __name__ == "__main__":
    main()
