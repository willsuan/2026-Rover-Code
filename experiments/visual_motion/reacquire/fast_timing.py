"""Interleave reference, fused and partly prepared recovery on identical exposures."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np

from rover_replay.records import canonical, digest, seal
from study_io import opencv
from . import (
    accelerated as fast,
    fast_audit,
    bundle,
    observer,
    compete,
    wide,
    timing,
    data,
)


def original(e, reader):
    guess = observer.estimate(e, reader.method, reader)
    large = wide.confirm(e, wide.proposal(e))
    consent = compete.decide(e, large)
    return (
        np.array(guess.correction) if consent.delta is None else consent.delta,
        consent.reason,
    )


def trial(e, reader, order):
    values = {}
    times = {}
    for k in order:
        start = perf_counter_ns()
        if k == "original":
            answer, reason = original(e, reader)
        else:
            if k == "prepared":
                first = fast.prepare(e.pixels[0], e.rotations[0])
                middle = perf_counter_ns()
                times["initial"] = middle - start
                start = middle
            else:
                first = None
            result = fast.estimate(e, reader, first)
            answer = result.retained
            reason = result.retained_reason
        times[k] = perf_counter_ns() - start
        values[k] = dict(reason=reason, answer=answer.tolist())
    times["both"] = times["prepared"] + times["initial"]
    if values["prepared"] != values["fused"]:
        raise ValueError("cached and direct results differ")
    return values, times


def report(times):
    elapsed = {k: np.array([r[k] for r in times]) for k in times[0]}
    summary = timing.report(elapsed)
    for k, v in elapsed.items():
        if np.any(v <= 0):
            raise ValueError("invalid timing interval")
        summary[k].update(
            paired_speedup=float(np.median(elapsed["original"] / v)),
            faster=int((elapsed["original"] > v).sum()),
        )
    return summary


def run(directory, out, latency, *, pilot=False, verify=False):
    opencv.serial()
    source = data.repository(directory, "test", pilot)
    reader = bundle.load()
    queries = timing.choose(source, pilot)
    methods = ("original", "fused", "prepared")
    for _, e in queries[:8]:
        trial(e, reader, methods)
    times = []
    outputs = []
    for j, (index, e) in enumerate(queries):
        k = j % len(methods)
        order = methods[k:] + methods[:k]
        values, elapsed = trial(e, reader, order)
        times.append(elapsed)
        outputs.append(dict(index=index, values=values, order=order))
    doc = dict(
        format="timed-return-1",
        scope="synthetic",
        pilot=pilot,
        source=source.inventory()[1],
        selection=reader.key,
        rows=outputs,
        code=fast_audit.inputs(),
        driver=digest(Path(__file__).read_bytes()),
        sampler=digest(Path(timing.__file__).read_bytes()),
    )
    raw = canonical(doc) + b"\n"
    if verify:
        if out.read_bytes() != raw:
            raise ValueError("different recovery outputs on repeat")
    else:
        seal(out, raw)
    record = dict(
        format="return-timing-1",
        pilot=pilot,
        scope="synthetic",
        source=digest(raw),
        machine=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        parallel=opencv.verify(),
        ns=times,
        summary=report(times),
    )
    seal(latency, canonical(record) + b"\n")
    return digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("directory", "out", "latency"):
        p.add_argument(k, type=Path)
    for k in ("pilot", "verify"):
        p.add_argument("--" + k, action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
