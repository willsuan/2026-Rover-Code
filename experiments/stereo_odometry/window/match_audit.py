"""Check the masked neighbor search against full distances and all saved tracks."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2 as cv
import numpy as np
from rover_replay.records import digest
from study_io import opencv

from .. import descriptors, sparse
from . import capture, fast, source


def packed(pairs):
    return np.array(
        [
            (a.queryIdx, a.trainIdx, b.trainIdx, a.distance, b.distance)
            for a, b in pairs
        ],
        dtype="<f8",
    ).reshape(-1, 5)


def compare(a, b):
    if a.shape != b.shape or not np.array_equal(a, b, equal_nan=True):
        raise ValueError("stereo search difference")


def costs(values):
    a = np.array(values) * 1.0e-6
    if not len(a) or not (a > 0).all():
        raise ValueError("timing data missing")
    return dict(
        count=len(a),
        median_ms=float(np.median(a)),
        p95_ms=float(np.quantile(a, 0.95)),
        worst_ms=float(a.max()),
    )


def both(record, tag, i, before, after):
    values = {}
    order = (("full", before), ("fast", after))
    for choice, func in order if i % 2 else order[::-1]:
        start = perf_counter_ns()
        values[choice] = func()
        record[tag + "_" + choice] = perf_counter_ns() - start
    return values["full"], values["fast"]


def audit(frames, pairs, progress=None):
    prev_initial = 0
    old = descriptors.Recovery()
    rows, times = [], []
    history = hashlib.sha256()
    iterator = iter(frames)
    index, stamp, first = next(iterator)
    prev = fast.Frame(first, old, capture.BUDGET)
    for i, (pair, (number, t, view)) in enumerate(zip(pairs, iterator, strict=True), 1):
        if pair.index != number or number != index + 1 or t - stamp != pair.duration:
            raise ValueError("unexpected route order")
        index, stamp = number, t
        elapsed = {}
        start = perf_counter_ns()
        current = fast.Frame(view, old, capture.BUDGET)
        elapsed["extract"] = perf_counter_ns() - start
        if pair.duration > capture.GAP:
            if len(pair.tracks) or pair.status != {
                "accepted": False,
                "reason": "capture_gap",
            }:
                raise ValueError("changed gap")
            rows.append(dict(index=number, gap=True))
        else:
            if min(len(prev.p), len(current.p)) < 2:
                seen = fast.join(prev, current)
                checked = np.empty((0, 5), "<f8")
            else:
                exact, quick = both(
                    elapsed,
                    "search",
                    i,
                    lambda: fast.neighbors(prev.d, current.d, False),
                    lambda: fast.neighbors(prev.d, current.d),
                )
                checked = packed(quick)
                compare(packed(exact), checked)
                ij = fast.indices(prev.p, current.p, quick)
                full, seen = both(
                    elapsed,
                    "correlate",
                    i,
                    lambda: fast.correlate(prev, current, ij, cache=False),
                    lambda: fast.correlate(prev, current, ij),
                )
                compare(capture.pack(full), capture.pack(seen))
            compare(capture.pack(pair.tracks), capture.pack(seen))
            history.update(np.array([number, len(checked)], "<i8").tobytes())
            history.update(checked.tobytes())
            rows.append(
                dict(
                    index=number,
                    gap=False,
                    neighbors=len(checked),
                    tracks=len(seen),
                    reused=prev.hits,
                    queries=prev.queries + current.queries - prev_initial,
                )
            )
        prev = current
        prev_initial = current.queries
        times.append(elapsed)
        if progress and i % 100 == 0:
            progress(i)
    fields = ("neighbors", "tracks", "reused", "queries")
    counts = {k: sum(x.get(k, 0) for x in rows) for k in fields}
    return dict(rows=rows, counts=counts, distances=history.hexdigest()), times


def run(root, number, folder, out, timing, verify=False, progress=None):
    opencv.serial()
    cv.setRNGSeed(86)
    route = source.resolve(number)
    pairs, key = capture.load(root, number, folder)
    result, times = audit(route.frames(root), pairs, progress)
    doc = dict(
        format="stereo-correspondence-check-1",
        scope="recorded",
        number=number,
        capture=key,
        code=capture.files(capture, descriptors, fast, sparse),
        driver=digest(Path(__file__).read_bytes()),
        **result,
    )
    names = sorted({name for r in times for name in r})
    record = capture.record(out, doc, verify)
    capture.record(
        timing,
        dict(
            format="stereo-correspondence-time-1",
            source=record,
            opencv=opencv.verify(),
            machine=platform.machine(),
            numpy=np.__version__,
            summary={k: costs([r[k] for r in times if k in r]) for k in names},
            ns=times,
        ),
        False,
    )
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("number", type=int, choices=source.DEVELOPMENT + source.RESERVED)
    for k in ("folder", "out", "timing"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda n: print(n, flush=True)))


if __name__ == "__main__":
    main()
