"""Three different causes can yield the very same recorded motion values."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from rover_dynamics.observations import RADIUS, TRACK
from rover_dynamics.recording import SENSOR_HEADER
from rover_replay.records import canonical, digest, seal
from .timing import MS, TICK, WRITERS, STREAMS, audit

CASES = ("reading_delay", "writer_delay", "internal_delay")
COUNT = 200
LATE = 5
ORIGIN = 2_000_000_000


def trace(case):
    if case not in CASES:
        raise ValueError("delay fixture")
    demand = np.repeat(
        np.array(
            [
                [0, 0],
                [0.45, 0.65],
                [0.75, 0.36],
                [0.0, 0.0],
                [-0.15, 0.27],
                [0.41, 0.40],
                [0.22, 0.18],
                [0, 0],
            ]
        ),
        25,
        axis=0,
    )
    velocity = np.zeros((COUNT + 1, 2))
    log = io.StringIO()
    out = csv.writer(log, lineterminator="\n")
    out.writerow(SENSOR_HEADER)
    for i, request in enumerate(demand):
        # Linear, initially resting time-invariant plant. This is an
        # observability counterexample, not a claim about the physical rover.
        j = i - (LATE if case in ("writer_delay", "internal_delay") else 0)
        u = demand[j] if j >= 0 else np.zeros(2)
        velocity[i + 1] = velocity[i] + 0.18 * (u - velocity[i])
        t = max(0, i + 1 - (LATE if case == "reading_delay" else 0))
        current = velocity[t]
        wheel = np.repeat(current / RADIUS, 3)
        out.writerow([20 * i, *request, *wheel, (current[1] - current[0]) / TRACK])
    return log.getvalue().encode()


def sidecar(raw, case):
    if case not in CASES:
        raise ValueError("unknown source of delay")
    offset = {s: (i + 1) * 137 * MS for i, s in enumerate(STREAMS)}
    clocks = {}
    for s in STREAMS:
        times = (ORIGIN - 250 * MS, ORIGIN + COUNT * TICK + 250 * MS)
        anchors = [[t + offset[s], t - 150_000, t + 150_000] for t in times]
        clocks[s] = dict(
            device="fixture-" + s,
            event="first_output" if s in WRITERS else "acquisition",
            epoch=1,
            rate_ppm=40,
            anchors=anchors,
        )
    rows = []
    for i in range(COUNT):
        issued = ORIGIN + i * TICK
        entry = dict(ms=20 * i, issued_ns=issued)
        for s in STREAMS:
            if s in WRITERS:
                event = issued + (LATE * TICK if case == "writer_delay" else 0)
                receive = event + 2 * MS
            else:
                event = issued + TICK - (LATE * TICK if case == "reading_delay" else 0)
                receive = issued + TICK + 2 * MS
            entry[s] = [i, 1, event + offset[s], receive]
        rows.append(entry)
    return (
        canonical(
            dict(
                format="motion-clock-1",
                source="synthetic",
                trace=digest(raw),
                host="sim-host",
                epoch=1,
                zero_ns=ORIGIN,
                first_sequence=0,
                clocks=clocks,
                ticks=rows,
            )
        )
        + b"\n"
    )


def examples():
    traces = {k: trace(k) for k in CASES}
    if len(set(traces.values())) != 1:
        raise ValueError("inconsistent observability example")
    raw = traces[CASES[0]]
    items = {"values.csv": raw}
    summary = {}
    for k in CASES:
        timing = sidecar(raw, k)
        items[k + ".json"] = timing
        report = audit(raw, timing, source="synthetic")
        summary[k] = report.interval(0, COUNT)
    items["comparison.json"] = (
        canonical(
            dict(
                scope="synthetic-identifiability-example",
                identical_sensor_values=digest(raw),
                ticks=COUNT,
                results=summary,
            )
        )
        + b"\n"
    )
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for name, blob in examples().items():
        path = a.folder / name
        if a.verify:
            if path.read_bytes() != blob:
                raise ValueError("changed timing example")
        else:
            seal(path, blob)


if __name__ == "__main__":
    main()
