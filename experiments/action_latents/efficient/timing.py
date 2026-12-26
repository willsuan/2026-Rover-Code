"""Time one observed start at a time. Keep correctness and clocks in separate files."""

from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np

from rover_replay.records import canonical, digest, parse
from .. import assessment, corpus, portable
from . import audit, decision

NAMES = ("paired", "unfused", "small", "student", "sadl", "ensemble", "no_wheels")
HEADS = ("small", "student", "sadl", "ensemble", "no_wheels")
READERS = ("unfused", "student", "no_wheels")
KINDS = {"sense": READERS, "head": HEADS, "whole": NAMES}
SESSIONS = tuple(range(0, 1024, 4))
KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def layers(paths, identity, video, names):
    trials = {}
    times = {}
    for tag in names:
        start = perf_counter_ns()
        trials[tag] = decision.Trial.load(
            *paths,
            identity,
            video,
            "student" if tag == "unfused" else tag,
            accelerated=tag != "unfused",
        )
        times[tag] = perf_counter_ns() - start
    return trials, times


def push(h, x):
    if x is None:
        h.update(b"none")
    elif isinstance(x, dict):
        h.update(canonical(sorted(x)))
        for k in sorted(x):
            push(h, x[k])
    elif isinstance(x, np.ndarray):
        if x.dtype.kind not in "biuf" or not np.isfinite(x).all():
            raise ValueError("invalid timed array")
        h.update(canonical([x.dtype.str, list(x.shape)]))
        h.update(x.tobytes())
    elif isinstance(x, tuple):
        for item in x:
            push(h, item)
    else:
        push(h, vars(x))


def fingerprint(result):
    h = sha256()
    push(h, result)
    return h.hexdigest()


def head(members, row):
    forecasts = [m.forward(row) for m in members]
    return assessment.ensemble(forecasts) if len(forecasts) > 1 else forecasts[0]


def call(kind, trial, obs, features):
    if kind == "sense":
        portable.check(obs, portable.STAMP, wheels=trial.gate.name != "no_wheels")
        return trial.replay.reader.inspect(**obs)
    if kind == "head":
        return head(trial.replay.members, features)
    if kind != "whole":
        raise ValueError("measurement type")
    return trial.evaluate(obs, portable.STAMP)


def sequence(trials, source, reverse, *, indices=SESSIONS, warm=5):
    if set(trials) != set(NAMES) or len(indices) < warm or warm < 1:
        raise ValueError("incomplete timing suite")
    receipts = {f"{kind}.{name}": [] for kind, names in KINDS.items() for name in names}
    elapsed = {key: [] for key in receipts}
    methods = list(receipts)
    use = set(indices)
    if tuple(sorted(use)) != indices or min(use) < 0:
        raise ValueError("expected increasing unique indices")
    samples = [obs for i, obs in enumerate(source) if i in use]
    if len(samples) != len(indices):
        raise ValueError("missing inputs")
    for j in range(-warm, len(samples)):
        record = samples[j + warm if j < 0 else j]
        omit = {k: v for k, v in record.items() if k != "encoder"}
        rows = {
            False: trials["student"].replay.reader.inspect(**record),
            True: trials["no_wheels"].replay.reader.inspect(**omit),
        }
        # A cyclic order balances drift across methods. Pass B reverses every pair.
        k = j % len(methods)
        order = methods[k:] + methods[:k]
        if reverse:
            order.reverse()
        for key in order:
            kind, name = key.split(".")
            trial = trials[name]
            obs = omit if name == "no_wheels" else record
            features = rows[name == "no_wheels"]
            start = perf_counter_ns()
            result = call(kind, trial, obs, features)
            delta = perf_counter_ns() - start
            if j >= 0:
                receipts[key].append(fingerprint(result))
                elapsed[key].append(delta)
            del result
        for kind in ("sense", "whole"):
            if (
                j >= 0
                and receipts[kind + ".unfused"][-1] != receipts[kind + ".student"][-1]
            ):
                raise ValueError("changed student result on the faster path")
    return receipts, elapsed


def summary(durations, n):
    if set(durations) != {f"{k}.{v}" for k, tags in KINDS.items() for v in tags}:
        raise ValueError("missing timing condition")
    report = {}
    for key, times in durations.items():
        if len(times) != n or any(type(t) is not int or t <= 0 for t in times):
            raise ValueError("invalid clock")
        x = np.asarray(times, dtype=float) * 1.0e-6
        report[key] = dict(
            n=n,
            median_ms=float(np.median(x)),
            p95_ms=float(np.quantile(x, 0.95)),
            p99_ms=float(np.quantile(x, 0.99)),
            maximum_ms=float(x.max()),
            over_100_ms=int((x > 100).sum()),
        )
    base = report["whole.unfused"]
    fast = report["whole.student"]
    gates = dict(
        median_10_pct=fast["median_ms"] <= 0.90 * base["median_ms"],
        lower_p95=fast["p95_ms"] < base["p95_ms"],
    )
    return dict(times=report, criteria=gates, pass_timing=all(gates.values()))


def backend():
    return dict(
        **audit.provenance(),
        decision=digest(Path(decision.__file__).read_bytes()),
        timing=digest(Path(__file__).read_bytes()),
        python=platform.python_version(),
        machine=platform.machine(),
        system=platform.system(),
        threads={k: os.environ.get(k) for k in KEYS},
    )


def measure(a):
    machine = backend()
    if any(machine["threads"][k] != "1" for k in KEYS[:3]) or (
        platform.system() == "Darwin" and machine["threads"][KEYS[-1]] != "1"
    ):
        raise ValueError("set numerical library threads to one")
    doc = parse(a.audit.read_bytes())
    if (
        doc.get("format") != "future-input-check-1"
        or not doc["identical"]
        or doc["source"] != audit.DEV_SOURCE
        or doc["backend"] != audit.provenance()
        or set(doc["cases"]) != set(audit.cache.FAULTS)
        or any(row["groups"] != 1024 or row["changed"] for row in doc["cases"].values())
    ):
        raise ValueError("verify all intermediate observations on this build first")
    paths = (a.models, a.reference, a.calibration)
    trials, loads = layers(
        paths, a.expected, a.video, NAMES[::-1] if a.verify else NAMES
    )
    receipts, elapsed = sequence(trials, audit.readings(a.source, "clean"), a.verify)
    body = canonical(
        dict(
            version="single-futures-1",
            backend=machine,
            audit=digest(a.audit.read_bytes()),
            models=portable.PRIMARY,
            video=a.video,
            calibration=a.expected,
            ids=list(SESSIONS),
            receipts=receipts,
        )
    )
    corpus.write_once(a.records, body, a.verify)
    times = dict(
        format="single-futures-time-1",
        records=digest(body),
        reverse=a.verify,
        init_ns=loads,
        durations_ns=elapsed,
        report=summary(elapsed, len(SESSIONS)),
    )
    if a.times.exists():
        raise ValueError("timings require fresh file")
    corpus.write_once(a.times, canonical(times), False)
    print(times["records"], times["report"]["pass_timing"])


def consolidate(records, first, second):
    raw = records.read_bytes()
    doc = parse(raw)
    expected = {f"{k}.{s}" for k, names in KINDS.items() for s in names}
    if (
        canonical(doc) != raw
        or doc["version"] != "single-futures-1"
        or doc["ids"] != list(SESSIONS)
        or set(doc["receipts"]) != expected
        or any(
            len(d) != len(SESSIONS)
            or any(type(h) is not str or len(h) != 64 for h in d)
            for d in doc["receipts"].values()
        )
        or any(
            doc["receipts"][k + ".student"] != doc["receipts"][k + ".unfused"]
            for k in ("sense", "whole")
        )
    ):
        raise ValueError("timed outputs not reconciled")
    reports = []
    for reverse, path in ((False, first), (True, second)):
        data = path.read_bytes()
        value = parse(data)
        if (
            canonical(value) != data
            or value["records"] != digest(raw)
            or value["reverse"] is not reverse
            or value["format"] != "single-futures-time-1"
            or set(value["init_ns"]) != set(NAMES)
            or any(type(t) is not int or t <= 0 for t in value["init_ns"].values())
        ):
            raise ValueError("mismatched passes")
        report = summary(value["durations_ns"], len(SESSIONS))
        if canonical(report) != canonical(value["report"]):
            raise ValueError("changed timing summary")
        reports.append(
            dict(
                digest=digest(data), reverse=reverse, init_ns=value["init_ns"], **report
            )
        )
    return dict(
        format="single-futures-decision-1",
        backend=doc["backend"],
        records=digest(raw),
        reports=reports,
        prefer_acceleration=all(r["pass_timing"] for r in reports),
        approval=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="stage", required=True)
    run = subs.add_parser("measure")
    for key in (
        "source",
        "models",
        "reference",
        "calibration",
        "audit",
        "records",
        "times",
    ):
        run.add_argument(key, type=Path)
    run.add_argument("--expected", required=True)
    run.add_argument("--video", required=True)
    run.add_argument("--verify", action="store_true")
    check = subs.add_parser("check")
    for key in ("records", "first", "second", "out"):
        check.add_argument(key, type=Path)
    check.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.stage == "measure":
        measure(a)
    else:
        report = consolidate(a.records, a.first, a.second)
        raw = canonical(report)
        corpus.write_once(a.out, raw, a.verify)
        print(digest(raw), report["prefer_acceleration"])


if __name__ == "__main__":
    main()
