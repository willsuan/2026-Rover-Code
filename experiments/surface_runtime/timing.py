"""Interleaved stage timings on identical controls, with setup charged separately."""

from __future__ import annotations
import numpy as np
from grip_recourse.bench import describe
from static_witness import evidence as E

STAGES = ("original", "cached", "cold", "warm", "nearest", "optimized")


def valid(dt):
    a = np.asarray(dt, float)
    return a.shape == (2,) and np.all(np.isfinite(a) & (a >= 0))


def validate(timing, previous):
    expected = {
        k: r["evidence"]["reason"] == "ok"
        for k, r in previous["observed"].items()
        if r["evidence"] and r["evidence"]["correction_mm"] > E.IGNORE_MM
    }
    prep = timing["preparation"]
    if (
        (prep is not None) != bool(previous["observed"])
        or prep is not None
        and not valid(prep)
        or set(timing["cases"]) != set(expected)
    ):
        raise ValueError("incomplete timing coverage")
    for key, record in timing["cases"].items():
        if (
            record["usable"] is not expected[key]
            or set(record["times"]) != set(STAGES)
            or any(not valid(v) for v in record["times"].values())
        ):
            raise ValueError("inconsistent timing record")


def summarize(records):
    runs = {k: [] for k in (*STAGES, "charged")}
    for times, prep in records:
        for stage, value in times.items():
            runs[stage].append(value)
        runs["charged"].append(np.add(times["warm"], prep))
    if not records:
        return None
    faster = {}
    for name in ("cached", "cold", "warm", "charged"):
        gap = np.subtract(runs["original"], runs[name])[:, 0]
        faster[name] = dict(
            lower_cpu=int((gap > 0).sum()),
            median_saved_cpu_ms=float(np.median(gap)),
        )
    return dict(
        count=len(records),
        times={name: describe(values) for name, values in runs.items()},
        paired=faster,
    )


def report(times, identity):
    prepared, missing, usable, sparse = [], [], [], []
    for entry in times:
        if entry["preparation"] is not None:
            prepared.append(entry["preparation"])
        for name, stage in entry["cases"].items():
            if name.startswith("missing_"):
                missing.append((stage["times"], [0.0, 0.0]))
            else:
                where = usable if stage["usable"] else sparse
                where.append((stage["times"], entry["preparation"]))
    return dict(
        format="surface-runtime-stages-v1",
        scope="synthetic",
        approval=False,
        equality=identity,
        prepared=describe(prepared),
        available=summarize(usable + sparse),
        usable=summarize(usable),
        uninformative=summarize(sparse),
        missing=summarize(missing),
    )
