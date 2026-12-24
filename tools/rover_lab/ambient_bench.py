"""Recalibrate generated logger traces and audit two-site interruption recovery."""

from __future__ import annotations

import argparse
from collections import Counter
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rover_replay import instrument_exchange
from rover_replay.records import canonical, digest, parse, seal
from rover_replay.site import (
    ambient as A,
    ambient_fixture as F,
    archive,
    calibration as C,
    fixture,
    report,
)

METHODS = ("raw", "median5", "ema")


def episode(seed, fault="none"):
    cap = dict(F.scope(seed, 1), source="bench-probe")
    ref, data, actual = F.exercise(seed, 1, fault=fault)
    packet = A.package(ref, data)
    result = A.evaluate(parse(packet), cap)
    return actual, result, digest(packet)


def summary(errors):
    v = np.asarray(errors, float)
    return dict(
        bias_c=float(v.mean()),
        mae_c=float(np.abs(v).mean()),
        p95_c=float(np.percentile(np.abs(v), 95)),
        rmse_c=sqrt(np.mean(v * v)),
    )


def stationary(seed, count):
    records = []
    errors = {k: [] for k in METHODS}
    inside = [0, 0]
    withheld = Counter()
    for i in range(count):
        actual, result, key = episode(seed + i)
        records.append([key, actual, result])
        if result["flags"]:
            withheld.update(result["flags"])
            continue
        z = result["instrument"]["derived"]
        for k in errors:
            errors[k].append(z["estimators_c"][k] - actual)
        value = result["values"]
        for j in (1, 2):
            inside[j - 1] += int(
                abs(value["value"] - actual) <= j * value["uncertainty"]
            )
    n = len(errors["raw"])
    if not n:
        raise ValueError("no available static readings")
    return dict(
        attempts=count,
        available=n,
        flags=dict(withheld),
        scores={k: summary(v) for k, v in errors.items()},
        within_1u=inside[0],
        within_2u=inside[1],
        episodes=digest(canonical(records)),
    )


def steps(seed, count):
    lag = {k: [] for k in METHODS}
    missed = 0
    for i in range(count):
        device = F.logger(seed + i)
        rng = np.random.default_rng([seed, i, 570373])
        base = rng.uniform(0, 37)
        target = base + (-4.0 if i % 2 else 4.0)
        values = [
            (device.read(base if j < 8 else target, rng) - device.offset) / device.slope
            for j in range(A.SAMPLES)
        ]
        history = list(A.filters(values))
        for k in METHODS:
            lag[k].append(
                next(
                    (
                        j - 8
                        for j in range(8, len(history))
                        if abs(history[j][k] - target) <= 0.4
                    ),
                    None,
                )
            )
        cap = dict(F.scope(seed + i, 1), source="bench-probe")
        ref, raw, _ = F.exercise(seed + i, 1)
        obj = parse(raw)
        for j, r in enumerate(obj["samples"]):
            r["count"] = device.read(base if j < 18 else target, rng)
        event = A.evaluate(parse(A.package(ref, canonical(obj))), cap)
        if not event["flags"] or event["values"]["value"] is not None:
            missed += 1
    return dict(
        n=count,
        late_step_delivered=missed,
        delay_samples={
            k: dict(Counter(str(v) for v in offsets)) for k, offsets in lag.items()
        },
    )


def faults(seed, count):
    table = {}
    for name in F.FAULTS[1:]:
        labels = Counter()
        for i in range(count):
            try:
                _, reading, _ = episode(seed + i, name)
            except ValueError as error:
                if (
                    name not in ("sensor", "clock")
                    or str(error) != "cross_site_instrument"
                ):
                    raise
                labels["identity_rejected"] += 1
                continue
            if (
                not reading["flags"]
                or reading["values"]["value"] is not None
                or reading["values"]["uncertainty"] is not None
            ):
                raise ValueError("invalid scalar accepted")
            labels.update(reading["flags"])
        table[name] = dict(labels)
    return dict(per_fault=count, labels=table)


def visits(root, seed):
    out = root / "archive"
    records = []
    for i in (1, 2):
        src = root / f"station-{i}"
        m = fixture.visit(src, seed, i, ambient_packet=F.packet(seed, i))
        rec = archive.prepare(src)
        steps = len(list(archive._plan(out, rec)))
        stop = (seed * 7 + i * 37) % steps
        try:
            archive.publish(out, rec, interrupt_after=stop)
        except InterruptedError:
            pass
        else:
            raise ValueError("not interrupted")
        try:
            archive.read(out, m["run"], m["site"])
        except FileNotFoundError:
            pass
        else:
            raise ValueError("partial publish")
        if not archive.publish(out, rec) or archive.publish(out, rec):
            raise ValueError("incorrect commit count")
        records.append(archive.read(out, m["run"], m["site"]))
        checked = instrument_exchange.inspect(out, m["run"], m["site"])
        if checked["reading"] is None or checked["manifest_sha256"] != rec.fingerprint:
            raise ValueError("instrument exchange")
    if records[0].assets["ambient"] == records[1].assets["ambient"]:
        raise ValueError("duplicate source")
    return dict(
        visits=[r.fingerprint for r in records], report=digest(report.html(records))
    )


def run(*, pilot=False):
    seed = 570379 if pilot else 570361
    # Separate every full, pilot and step group, including the logger draw.
    offset = 100000 if pilot else 0
    doc = dict(
        format="ambient-bench-1",
        scope="synthetic",
        pilot=pilot,
        seed=seed,
        offset=offset,
        static=stationary(seed + offset, 16 if pilot else 2048),
        steps=steps(seed + offset + 10000, 8 if pilot else 512),
        faults=faults(seed + offset + 20000, 2 if pilot else 32),
        code={
            p.name: digest(p.read_bytes())
            for p in (
                Path(__file__),
                Path(A.__file__),
                Path(C.__file__),
                Path(F.__file__),
            )
        },
    )
    with TemporaryDirectory() as folder:
        doc["recovery"] = [
            visits(Path(folder) / str(i), seed + offset + 30000 + i)
            for i in range(1 if pilot else 10)
        ]
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    doc = run(pilot=a.pilot)
    raw = canonical(doc) + b"\n"
    if a.verify:
        if raw != a.out.read_bytes():
            raise ValueError("changed ambient evidence")
    else:
        seal(a.out, raw)
    print(digest(raw))


if __name__ == "__main__":
    main()
