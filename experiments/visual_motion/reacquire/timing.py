"""Measure incremental CPU cost for a position-only correction on camera return."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2
import numpy as np

from rover_replay.records import canonical, digest, seal
from study_io import opencv
from . import cache, data, model, observer, wide

METHODS = ("spectral", "projected", "appearance", "selected", "checked")
SEED = 539133


def choose(source, pilot):
    count = 8 if pilot else 256
    chosen = np.random.default_rng(SEED).choice(
        source.recipe["groups"], count, replace=False
    )
    indices = set(chosen.tolist())
    found = {
        row["index"]: cache.observations(x)
        for row, x in source.read()
        if row["index"] in indices
    }
    return [(int(i), found[i]) for i in chosen]


def estimate(e, reader, method):
    if method in ("spectral", "projected", "appearance"):
        return observer.estimate(e, method, reader).correction
    local = observer.estimate(e, reader.method, reader)
    if method == "selected":
        return local.correction
    if method != "checked":
        raise ValueError("unknown timed method")
    checked = wide.confirm(e, wide.proposal(e))
    if checked.delta is not None:
        return tuple(map(float, checked.delta))
    return local.correction


def measure(queries, reader):
    for _, e in queries[:8]:
        for k in METHODS:
            estimate(e, reader, k)
    times = {k: [] for k in METHODS}
    results = []
    for i, (index, e) in enumerate(queries):
        j = i % len(METHODS)
        row = {}
        for k in METHODS[j:] + METHODS[:j]:
            start = perf_counter_ns()
            row[k] = estimate(e, reader, k)
            times[k].append(perf_counter_ns() - start)
        results.append(dict(index=index, correction_m=row))
    return results, times


def report(times):
    summary = {}
    for k, elapsed in times.items():
        ms = np.array(elapsed) * 1e-6
        if not len(ms) or np.any(ms < 0):
            raise ValueError("invalid duration")
        summary[k] = dict(
            n=len(ms),
            median_ms=float(np.median(ms)),
            p95_ms=float(np.quantile(ms, 0.95)),
            p99_ms=float(np.quantile(ms, 0.99)),
            max_ms=float(ms.max()),
            at20ms=int((ms >= 20).sum()),
            at100ms=int((ms >= 100).sum()),
        )
    return summary


def run(directory, weights, out, timing, *, pilot=False, verify=False):
    opencv.serial()
    source = data.repository(directory, "test", pilot)
    reader = model.Model.load(weights, pilot=pilot)
    queries = choose(source, pilot)
    results, times = measure(queries, reader)
    doc = dict(
        format="gap-time-observations-1",
        scope="synthetic",
        pilot=pilot,
        selection=reader.key,
        source=source.inventory()[1],
        selected=reader.method,
        seed=SEED,
        rows=results,
        dependencies=cache.identity(),
        code={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (model, observer, wide)
        },
        driver=digest(Path(__file__).read_bytes()),
    )
    raw = canonical(doc) + b"\n"
    if verify:
        if out.read_bytes() != raw:
            raise ValueError("different timed corrections")
    else:
        seal(out, raw)
    info = dict(
        format="gap-timing-1",
        scope="synthetic",
        observations=digest(raw),
        machine=platform.machine(),
        system=platform.system(),
        version=platform.release(),
        opencv=cv2.__version__,
        threads=cv2.getNumThreads(),
        parallel=opencv.verify(),
        python=platform.python_version(),
        numpy=np.__version__,
        nanoseconds=times,
        summary=report(times),
    )
    seal(timing, canonical(info) + b"\n")
    return digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "weights", "out", "timing"):
        p.add_argument(name, type=Path)
    for name in ("verify", "pilot"):
        p.add_argument("--" + name, action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
