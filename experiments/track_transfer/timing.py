"""Compare complete numerical forecasts on one host CPU, with a validated request."""

from __future__ import annotations
import argparse
from pathlib import Path
import time

import numpy as np
from rover_replay.records import canonical, digest
from . import recordings as rec, predict, study, train, mechanics as motion


def menu(q, index, size):
    """Share a measured history across real command sequences for cost tests only."""
    if not (1 <= size <= len(q.control) and 0 <= index < len(q.control)):
        raise ValueError("invalid menu request")
    row = (index + np.arange(size) * 31) % len(q.control)
    return rec.Request(q.history[np.full(size, index)], q.control[row])


def reference(roster, kind):
    if kind == "saturated":
        return lambda q: motion.integrate(roster.saturated.rates(q))
    if kind == "command":
        return lambda q: motion.integrate(roster.commands.rates(q))
    if kind in predict.LEARNED:
        return lambda q: roster.learned(q, kind, False)[0]
    raise ValueError("unsupported timing control")


def bench(functions, q, reverse=False, repeat=120, sizes=(1, 7, 48)):
    rng = np.random.default_rng(4792)
    selected = rng.integers(len(q.control), size=repeat + 8)
    timings = {}
    fingerprints = {}
    for size in sizes:
        batch = {k: [] for k in functions}
        fingerprints[str(size)] = {k: [] for k in functions}
        for step, i in enumerate(selected):
            x = menu(q, i, size)
            keys = list(functions)
            rng.shuffle(keys)
            if reverse:
                keys.reverse()
            for k in keys:
                fn = functions[k]
                start = time.perf_counter_ns()
                a = fn(x)
                elapsed = (time.perf_counter_ns() - start) * 1e-6
                rec.measure(a, (size, rec.STEPS, 3))
                fingerprints[str(size)][k].append(digest(a.tobytes()))
                if step >= 8:
                    batch[k].append(elapsed)
        timings[str(size)] = {
            k: dict(
                median_ms=float(np.median(x)),
                p95_ms=float(np.percentile(x, 95)),
                max_ms=float(max(x)),
                n=len(x),
            )
            for k, x in batch.items()
        }
    return timings, digest(canonical(fingerprints))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "weights", "selection", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--expected", required=True)
    args = p.parse_args()
    train.setup(train.SEEDS[0])
    roster = predict.Roster.load(args.weights)
    choice = study.validate(args.selection.read_bytes(), args.expected, roster)
    q = rec.load(args.data, "dev").request
    functions = {
        k: reference(roster, k) for k in ("command", "saturated", "teacher", "inertial")
    }
    times, h = bench(functions, q)
    alternate, other = bench(functions, q, True)
    if h != other:
        raise ValueError("changing timing order changed predictions")
    payload = dict(
        measurement="host_cpu_ms",
        menu=h,
        selection=args.expected,
        chosen=choice["chosen"],
        forward=times,
        reverse=alternate,
    )
    print(train.write(args.output, canonical(payload), False))


if __name__ == "__main__":
    main()
