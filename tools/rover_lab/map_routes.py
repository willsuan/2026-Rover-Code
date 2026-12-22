"""Paired trials of staging with an unchanged prior and hidden obstacles."""

from __future__ import annotations
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import cv2 as cv
import numpy as np
from rover_replay.route_trial import FAULTS, HAZARDS, run_route
from rover_replay.records import canonical, natural, seal


def one(job):
    seed, layout, fault, weight = job
    cv.setNumThreads(1)
    row = dict(seed=seed, layout=layout, fault=fault)
    for enabled in (True, False) if seed % 2 else (False, True):
        if fault != "none" and not enabled:
            continue
        trial = run_route(
            seed, fault, layout=layout, mapping=enabled, detour_weight=weight
        )
        row["mapping" if enabled else "prior"] = trial.summary
    return row


def invalid(row):
    return bool(
        row["false_green"]
        or row["contact"]
        or row["blind_ticks"]
        or row["resume_ticks"]
        or (
            row["verified"]
            and (
                not row["independent_in_band"]
                or row.get("layout") in ("wall", "terminal")
                or row["fault"] not in ("none", "jump")
            )
        )
    )


def summary(rows):
    nominal = [r for r in rows if r["fault"] == "none"]
    groups = {}
    for layout in HAZARDS:
        part = [r for r in nominal if r["layout"] == layout]

        def score(key):
            data = [r[key] for r in part]
            ok = [s for s in data if s["verified"]]
            return dict(
                verified=len(ok),
                attempts=len(data),
                held=dict(Counter(s["reason"] for s in data if not s["verified"])),
                peak_replans=max(s.get("detours", 0) for s in data),
                minimum_clearance_m=min(s["minimum_clearance_m"] for s in data),
                median_ms=float(np.median([s["elapsed_ms"] for s in ok]))
                if ok
                else None,
            )

        groups[layout] = {key: score(key) for key in ("prior", "mapping")}
    faults = [r["mapping"] for r in rows if r["fault"] != "none"]
    bad = sum(invalid(r[key]) for r in rows for key in ("prior", "mapping") if key in r)
    # Resample by complete scene. Variants sharing a seed are correlated.
    weighted = {}
    for r in nominal:
        if r["layout"] in ("near", "ridge", "bend", "double"):
            weighted.setdefault(r["seed"], []).append(
                int(r["mapping"]["verified"]) - int(r["prior"]["verified"])
            )
    delta = np.array(list(weighted.values()))
    draws = (
        np.random.default_rng(37514)
        .choice(delta.mean(axis=1), size=(10000, len(delta)))
        .mean(axis=1)
    )
    return dict(
        scope="virtual-scan-overlay",
        opencv=cv.__version__,
        paired_scenes=len(delta),
        pairs=len(nominal),
        detour_pairs=int(delta.size),
        gains=int(np.sum(delta > 0)),
        losses=int(np.sum(delta < 0)),
        detour_change=float(delta.mean()),
        interval_95=np.quantile(draws, [0.025, 0.975]).tolist(),
        by_layout=groups,
        faults=len(faults),
        faults_not_reached=sum(f["trigger_ms"] is None for f in faults),
        prohibited=bad,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=492217)
    p.add_argument("--count", type=int, default=15)
    p.add_argument("--fault-seeds", type=int, default=2)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--detour-weight", type=float, default=10.0)
    a = p.parse_args()
    natural(a.seed, 1, 2**31 - 2000)
    natural(a.count, 1, 1000)
    natural(a.fault_seeds, 0, min(100, a.count))
    natural(a.workers, 1, 16)
    jobs = [
        (a.seed + i, layout, "none") for i in range(a.count) for layout in HAZARDS
    ] + [(a.seed + i, "ridge", f) for i in range(a.fault_seeds) for f in FAULTS[1:]]
    jobs = [(*j, a.detour_weight) for j in jobs]
    results = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for row in pool.map(one, jobs):
            results.append(row)
            if len(results) % 35 == 0:
                print(len(results), flush=True)
    report = summary(results)
    report["detour_weight"] = a.detour_weight
    seal(a.output, canonical(dict(**report, rows=results)) + b"\n")
    print(canonical({k: v for k, v in report.items() if k != "by_layout"}).decode())
    if report["prohibited"] or report["faults_not_reached"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
