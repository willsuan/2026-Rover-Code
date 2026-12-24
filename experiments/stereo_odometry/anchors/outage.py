"""Measure error away from the stationary tail on an actual moving GPS gap."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rover_replay.records import digest
from ..window import capture
from . import alignment as A, present, score as Q, trials as T, stream

RANGES = (10, 25, 50)


def indices(doc, ids, truth, seed):
    times = np.array(doc["times"])
    start = (times[0] + times[-1]) // 2 - 45 * stream.SECOND
    end = start + 90 * stream.SECOND
    events = T.draw(doc, seed, "outage")
    before = [e for e in events if e.capture_us <= start]
    after = [e for e in events if e.capture_us >= end]
    if not before or not after:
        raise ValueError("outage not bracketed")
    left, right = before[-1].receipt_us, after[0].receipt_us
    keep = np.flatnonzero((times[ids] >= left) & (times[ids] < right))
    if len(keep) < 2:
        raise ValueError("no withheld samples inside blackout")
    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(truth[keep], axis=0), axis=1))]
    at = {"last": int(keep[-1])}
    for distance in RANGES:
        j = int(np.searchsorted(along, distance))
        if j < len(keep):
            at[str(distance)] = int(keep[j])
    return dict(
        n=len(keep),
        first=int(ids[keep[0]]),
        last=int(ids[keep[-1]]),
        seconds=float((times[ids[keep[-1]]] - times[ids[keep[0]]]) * 1.0e-6),
        arc_m=float(along[-1]),
    ), at


def measure(doc, ids, truth, rows, y):
    values = []
    where = {(r["condition"], r["seed"]): i for i, r in enumerate(rows)}
    for r in rows:
        if r["condition"] != "outage":
            continue
        seed = r["seed"]
        stats, at = indices(doc, ids, truth, seed)
        result = {}
        for kind in ("primary", "outage"):
            path = y[where[kind, seed]]
            result[kind] = {
                k: {
                    name: float(np.linalg.norm(z[ids[index]] - truth[index]))
                    for name, index in at.items()
                }
                for k, z in zip(A.METHODS, path, strict=True)
            }
        values.append(
            dict(
                seed=seed,
                **stats,
                samples={k: int(ids[j]) for k, j in at.items()},
                errors=result,
            )
        )
    return values


def run(out, number, pilot=False, verify=False):
    doc, key = T.inputs(out, number)
    root = T.storage(out, number, pilot)
    trial, y, rows = Q.load(root, doc, key, pilot)
    labels = (out / str(number) / "reference.json").read_bytes()
    ids, truth = Q.reference(labels, doc, key)
    values = measure(doc, ids, truth, rows, y)
    tail = doc["given"]["indices"][-1]
    after = np.vstack((doc["given"]["xy"][-1], truth[ids > tail]))
    record = dict(
        format="motion-during-outage-1",
        scope=doc["scope"],
        input=key,
        reference=digest(labels),
        trial=trial,
        pilot=pilot,
        route=number,
        rows=values,
        driver=digest(Path(__file__).read_bytes()),
        scorer=digest(Path(Q.__file__).read_bytes()),
        final_gap_s=(doc["times"][-1] - doc["times"][tail]) * 1.0e-6,
        final_arc_m=float(np.linalg.norm(np.diff(after, axis=0), axis=1).sum()),
    )
    return capture.record(root / "outage.json", record, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("number", type=int, choices=present.SECTIONS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
