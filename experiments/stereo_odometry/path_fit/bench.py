"""Single-worker per-step correction time without image processing or file operations."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np

from rover_replay.records import digest
from ..exposure_transfer import capture
from ..trails import timing
from . import study, model


def block(methods, part, histories):
    order = tuple(methods)
    start = part % len(order)
    names = order[start:] + order[:start]
    times = []
    observation = histories["factory"]
    for sequence in (names, names[::-1]):
        results = {}
        for family in sequence:
            correction = methods[family]
            periods = []
            for i, row in enumerate(observation):
                before = perf_counter_ns()
                actual = model.apply(correction, [row])[0]
                elapsed = perf_counter_ns() - before
                if actual != histories[family][i] or elapsed <= 0:
                    raise ValueError("changed camera update or clock")
                periods.append(elapsed)
            results[family] = periods
        times.append(results)
    return times


def benchmark(root, prior, folder, expected, out):
    parallel = timing.preflight()
    _, histories, key = study.gather(root, prior, folder, "eval", expected, verify=True)
    _, methods = study.frozen(folder, expected)
    values = [dict(), dict()]
    index = 0
    for series in histories.values():
        # Exclude only launch. Measure every attempted interval in both orders.
        count = len(series["factory"])
        for correction in methods.values():
            model.apply(correction, series["factory"][:8])
        for i in range(1, count, 32):
            batch = block(methods, index, {k: v[i : i + 32] for k, v in series.items()})
            index += 1
            for rep, result in zip(values, batch, strict=True):
                for family, samples in result.items():
                    rep.setdefault(family, []).extend(samples)
    summary = {}
    for family in methods:
        reports = []
        for rep in values:
            samples = np.asarray(rep[family]) * 1e-3
            reports.append(
                dict(
                    n=len(samples),
                    median_us=float(np.median(samples)),
                    p95_us=float(np.percentile(samples, 95)),
                    p99_us=float(np.percentile(samples, 99)),
                    max_us=float(samples.max()),
                )
            )
        summary[family] = reports
    return capture.write(
        out,
        dict(
            format="path-compute-1",
            source=key,
            driver=digest(Path(__file__).read_bytes()),
            parallel=parallel,
            machine=platform.machine(),
            python=platform.python_version(),
            summary=summary,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--fit", required=True, dest="expected")
    print(benchmark(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
