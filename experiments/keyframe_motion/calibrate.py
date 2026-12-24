"""Fit endpoint scale on development and calibrate by independent motion."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import math
import numpy as np

from . import design as D, cohort as C, select, quality as Q


def measure(model, data):
    z = D.prepare(data.sensor, model.recipe)
    y, mass, _ = model.evaluate(data.sensor, z)
    evidence = Q.features(data.sensor, z, y, mass)
    # The estimator above only receives observations.
    d = Q.norm(y[:, -1, :2] - data.truth[:, -1, :2])
    return evidence, d


def scale(evidence, d):
    center = evidence.data.mean(0)
    spread = evidence.data.std(0).clip(1.0e-4)
    x = np.clip((evidence.data - center) / spread, -4.0, 4.0)
    y = np.log(0.002 + d)
    w = np.linalg.solve(
        x.T @ x + 0.03 * len(x) * np.eye(x.shape[1]), x.T @ (y - y.mean())
    )
    return Q.Diagnostic(
        tuple(center), tuple(spread), tuple(w), float(y.mean()), 1.0, 1.0
    )


def quantile(ratios, groups):
    results = {}
    for k, idx in groups.items():
        value = ratios[idx].max(1)
        n = len(value)
        rank = min(n, math.ceil(0.95 * (n + 1)))
        bound = float(np.sort(value)[rank - 1])
        results[k] = dict(motions=n, rank=rank, bound=bound)
    return max(item["bound"] for item in results.values()), results


def fit(model, dev, data):
    if dev.motions & data.motions:
        raise ValueError("calibration overlaps development")
    raw = scale(*measure(model, dev))
    groups = C.grouped(data)
    evidence, d = measure(model, data)
    bounds = {}
    details = {}
    for name, base in raw.radius(evidence).items():
        bounds[name], details[name] = quantile(d / base, groups)
    return replace(raw, fixed_m=bounds["fixed"], multiplier=bounds["scaled"]), details


def build(source, folder):
    name, readers, key = select.read(source, folder)
    data = source.read("cal")
    training, dev, _ = source.development()
    if training.motions & data.motions:
        raise ValueError("calibration overlaps fitting")
    diagnostic, details = fit(readers[name], dev, data)
    doc = dict(
        format="keyframe-calibration-1",
        scope="synthetic",
        pilot=source.pilot,
        selection=key,
        method=name,
        code=C.software(Q),
        driver=C.digest(Path(__file__).read_bytes()),
        inputs=data.ids,
        fields=list(Q.FIELDS),
        calibration=details,
        parameters=asdict(diagnostic),
    )
    return (
        doc,
        diagnostic,
        (name, readers, key),
        (training.motions | dev.motions | data.motions),
    )


def run(source, folder, verify=False):
    doc, *_ = build(source, folder)
    return C.store(folder / "diagnostic.json", doc, verify)


def read(source, folder):
    doc, q, selection, motions = build(source, folder)
    key = C.store(folder / "diagnostic.json", doc, True)
    return key, q, selection, motions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("search", "pool", "data", "folder"):
        p.add_argument(k, type=Path)
    for flag in ("pilot", "verify"):
        p.add_argument("--" + flag, action="store_true")
    a = p.parse_args()
    print(run(C.Source(a.search, a.pool, a.data, a.pilot), a.folder, a.verify))


if __name__ == "__main__":
    main()
