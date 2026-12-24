"""Compare one-pass checked inference with all archived batch decisions."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
import time
import numpy as np

from rover_replay import progress
from rover_replay.clock import Stamp
from rover_replay.records import digest, canonical, parse, seal
from . import evaluate, export, recordings, evidence, flights

BASE = 10000


def observations(tape, j):
    x = tape.inputs
    plan = progress.Reference(
        f"run-{j}",
        1,
        1,
        BASE,
        "course",
        "sim-pose",
        tuple(tuple(map(float, row)) for row in x.target[j]),
        tuple(map(float, x.goal[j])),
    )
    identity = plan.identity

    def samples():
        for k, ms in enumerate(evidence.TIMES):
            taken = Stamp(1, BASE + int(ms), 1)
            yield progress.Sample(
                identity,
                plan.source,
                k,
                taken,
                taken.ms + 8,
                True,
                True,
                tuple(map(float, x.measured[j, k])),
                tuple(tuple(map(float, v)) for v in x.requests[j, k]),
            )

    return plan, samples()


def compare(tape, reference, threshold, clock=None):
    active = tape.active
    errors = []
    first = []
    ties = 0
    for j, mask in enumerate(active):
        plan, stream = observations(tape, j)
        monitor = progress.Monitor(plan)
        when = -1
        for k, row in enumerate(stream):
            if not mask[k]:
                break
            now = row.taken.ms + 10
            if clock is not None:
                start = time.perf_counter_ns()
            result = monitor.add(row, now_ms=now)
            if clock is not None:
                clock.append(time.perf_counter_ns() - start)
            if not result.usable(monitor.identity, now):
                raise ValueError(f"lost pose evidence {j}/{k} {result.fault}")
            if (result.score > threshold) != (reference[j, k] > threshold):
                raise ValueError(f"progress decision changed {j}/{k}")
            errors.append(abs(result.score - reference[j, k]))
            ties += int(reference[j, k] == threshold)
            if result.warning_ms is not None:
                when = result.warning_ms - BASE
        first.append(when)
    if len(errors) != active.sum() or not np.array_equal(
        first, evaluate.calibrate.alarms(reference, threshold, active)
    ):
        raise ValueError("progress warning mismatch")
    worst = max(errors)
    if worst > 2e-5:
        raise ValueError("progress score mismatch")
    return dict(
        n=len(first),
        count=len(errors),
        first=digest(canonical(first)),
        exact_ties=ties,
        maximum_error=float(worst),
        source=tape.identity,
    )


def timing(values):
    if not values:
        raise ValueError("missing stream measurements")
    x = np.asarray(values, dtype=np.float64) * 0.001
    perc = np.percentile(x, [50, 95, 99])
    return dict(
        n=len(x),
        host=platform.machine(),
        system=platform.system(),
        python=platform.python_version(),
        numpy=np.__version__,
        median=float(perc[0]),
        p95=float(perc[1]),
        p99=float(perc[2]),
        maximum=float(x.max()),
    )


def run(tapes, models, calibration, out, *, evaluation=False, verify=False, log=None):
    rules, nets = evaluate.parameters(tapes, models, calibration)
    cutoff = rules["linear"]["threshold"]
    if digest(export.build(tapes, models, calibration)) != progress.PROFILE:
        raise ValueError("progress export")
    clock = [] if not verify else None
    parts = {}
    for k in flights.SIZES if evaluation else recordings.PARTS:
        t = recordings.read(tapes, k)
        parts[k] = compare(t, nets["linear"](t.inputs), cutoff, clock)
        if log:
            log(f"{k} {parts[k]['count']} samples")
    description = dict(
        format="progress-stream-1",
        scope="synthetic",
        evaluation=evaluation,
        profile=progress.PROFILE,
        monitor=digest(Path(progress.__file__).read_bytes()),
        code=digest(Path(__file__).read_bytes()),
        parts=parts,
    )
    if verify:
        blob = out.read_bytes()
        obj = parse(blob)
        if canonical(obj) + b"\n" != blob:
            raise ValueError("noncanonical progress timing record")
        saved = obj.pop("add_us")
        if (
            obj != description
            or saved["n"] != sum(v["count"] for v in parts.values())
            or not 0
            < saved["median"]
            <= saved["p95"]
            <= saved["p99"]
            <= saved["maximum"]
        ):
            raise ValueError("different stream analysis")
    else:
        blob = canonical(dict(description, add_us=timing(clock))) + b"\n"
        seal(out, blob)
    return digest(blob)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("tapes", "models", "calibration", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--evaluation", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args()), log=lambda x: print(x, flush=True)))
