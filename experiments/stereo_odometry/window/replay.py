"""Preserve identical stereo measurements for both readouts and repeat checks."""

from __future__ import annotations

from dataclasses import asdict
import argparse
from pathlib import Path
from time import perf_counter_ns
import cv2
import numpy as np

from study_io import opencv
from rover_replay.records import digest, parse
from .. import devon
from . import bundle, landmarks, tracker, capture, source, measure


def code():
    return capture.files(bundle, landmarks, tracker, capture) | {
        "runner": digest(Path(__file__).read_bytes())
    }


def predict(pairs, width, ratio, iterations, progress=None, solver=bundle.solve):
    t = tracker.Tracker(devon.CAMERA, width, ratio, iterations, solver=solver)
    rows = []
    elapsed = []
    for i, pair in enumerate(pairs, 1):
        start = perf_counter_ns()
        update = t.update(pair)
        elapsed.append(perf_counter_ns() - start)
        row = asdict(update)
        for name in ("relative", "rolling"):
            if row[name] is not None:
                row[name] = row[name].tolist()
        rows.append(dict(index=pair.index, **row))
        if progress and i % 100 == 0:
            progress(i)
    return rows, elapsed


def choose(folder, number, key, pairs, measurement):
    if measurement == "original":
        return bundle.solve, None
    adjustment, signature = measure.load(folder, number, key, pairs)
    return adjustment.solver(measurement), signature


def run(
    root,
    number,
    folder,
    out,
    timing,
    width,
    ratio=1.0,
    iterations=6,
    *,
    measurement="original",
    verify=False,
    progress=None,
):
    opencv.serial()
    cv2.setRNGSeed(86)
    pairs, key = capture.load(root, number, folder, recheck=True)
    if not 1 <= width <= 6 or not 1 <= iterations <= 8 or not 0.1 <= ratio <= 10:
        raise ValueError("invalid configuration")
    solver, patches = choose(folder, number, key, pairs, measurement)
    rows, times = predict(pairs, width, ratio, iterations, progress, solver)
    result = dict(
        format="stereo-window-replay-1",
        scope="recorded",
        number=number,
        code=code(),
        capture=key,
        measurement=measurement,
        patches=patches,
        width=width,
        ratio=float(ratio),
        iterations=iterations,
        rows=rows,
    )
    signal = capture.record(out, result, verify)
    ms = np.array(times) * 1.0e-6
    capture.record(
        timing,
        dict(
            format="stereo-window-time-1",
            source=signal,
            opencv=opencv.verify(),
            median_ms=float(np.median(ms)),
            p95_ms=float(np.quantile(ms, 0.95)),
            maximum_ms=float(ms.max()),
            ns=times,
        ),
        False,
    )
    return signal


def open_result(folder, number, pairs, key, raw):
    doc = parse(raw)
    if (
        doc["format"] != "stereo-window-replay-1"
        or doc["scope"] != "recorded"
        or doc["code"] != code()
        or doc["capture"] != key
        or doc["number"] != number
        or len(doc["rows"]) != len(pairs)
    ):
        raise ValueError("unmatched trajectory")
    _, patches = choose(folder, number, key, pairs, doc["measurement"])
    if doc["patches"] != patches:
        raise ValueError("changed disparity measurements")
    for pair, row in zip(pairs, doc["rows"], strict=True):
        if row["index"] != pair.index:
            raise ValueError("window indexing")
        for k in ("relative", "rolling"):
            if (row[k] is None) != (pair.pose is None):
                raise ValueError("changed stereo coverage")
            if row[k] is not None:
                q = np.asarray(row[k], float)
                tracker.bounded(q, pair.pose)
                if row["reason"] and not np.array_equal(q, pair.pose):
                    raise ValueError("changed fallback")
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("number", type=int, choices=source.DEVELOPMENT + source.RESERVED)
    for k in ("folder", "out", "timing"):
        p.add_argument(k, type=Path)
    p.add_argument("width", type=int)
    p.add_argument("--ratio", type=float, default=1.0)
    p.add_argument("--iterations", type=int, default=6)
    p.add_argument(
        "--measurement", choices=("original", *measure.METHODS), default="original"
    )
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda n: print(n, flush=True)))


if __name__ == "__main__":
    main()
