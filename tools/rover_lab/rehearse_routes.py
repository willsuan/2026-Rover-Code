"""Run matched, independent closed-loop scenarios and keep the full denominator."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import platform

import cv2
import numpy as np

from rover_replay.records import canonical, natural, seal
from rover_replay.route_trial import FAULTS, run_route


def one(job):
    seed, fault = job
    return run_route(seed, fault).summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=211)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--fault-seeds", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    natural(args.seed, 0, 2**32 - 1)
    natural(args.count, 1, 100000)
    natural(args.fault_seeds, 0, args.count)
    natural(args.workers, 1, 64)
    jobs = [(args.seed + i, "none") for i in range(args.count)] + [
        (args.seed + i, f) for i in range(args.fault_seeds) for f in FAULTS[1:]
    ]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(one, jobs))
    else:
        results = [one(job) for job in jobs]
    refs = {r["seed"]: r for r in results if r["fault"] == "none"}
    faults = [r for r in results if r["fault"] != "none"]
    ok = sum(s["verified"] and s["independent_in_band"] for s in refs.values())
    prohibited = [
        s
        for s in results
        if s["false_green"]
        or s["contact"]
        or s["blind_ticks"]
        or s["resume_ticks"]
        or (s["fault"] not in ("none", "jump") and s["verified"])
    ]
    missing = sum(r["trigger_ms"] is None for r in faults)
    metrics = dict(
        scope="synthetic",
        python=platform.python_version(),
        opencv=cv2.__version__,
        numpy=np.__version__,
        attempts=len(refs),
        verified=ok,
        faults=len(faults),
        faults_not_reached=missing,
        prohibited_runs=len(prohibited),
        jump_rejections=sum(
            s["rejected_fixes"] for s in faults if s["fault"] == "jump"
        ),
    )
    seal(args.output, canonical(dict(metrics=metrics, results=results)) + b"\n")
    print(canonical(metrics).decode())
    return 1 if prohibited or missing or ok * 10 < len(refs) * 9 else 0


if __name__ == "__main__":
    raise SystemExit(main())
