"""Bounded sweep of free-load transfers. Keeps failures and attempted injections."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rover_replay.manip.pick_trial import FAULTS, trial
from rover_replay.records import canonical, seal


def one(job):
    seed, fault, dt = job
    return trial(seed, fault, dt=dt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=71731)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not 4 <= args.count <= 10000 or not 1 <= args.workers <= 12 or args.seed < 0:
        p.error("trial settings")
    jobs = [(args.seed + i, "none", 0.002) for i in range(args.count)]
    jobs.extend((args.seed + i, "none", 0.001) for i in range(4))
    jobs.extend((args.seed + i, f, 0.002) for i in range(4) for f in FAULTS[1:])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(one, jobs))
    nominal = rows[: args.count]
    matched = rows[args.count : args.count + 4]
    faults = rows[args.count + 4 :]
    ok = [r for r in nominal if r["outcome"] == "verified"]
    summary = dict(
        scope="synthetic-free-block",
        seed=args.seed,
        attempts=args.count,
        verified=len(ok),
        faults=len(faults),
        injected=sum(r["injected"] for r in faults),
        bad_completions=sum(r["outcome"] == "verified" for r in faults),
        fail=Counter(r["reason"] for r in nominal if r["reason"]),
        timestep_mismatch=sum(
            a["outcome"] != b["outcome"] for a, b in zip(nominal, matched)
        ),
        nominal_unintended_contact=sum(r["unintended_contact"] for r in nominal),
        max_error_rad=max(r["tracking_rad"] for r in nominal),
        min_carry_clearance_m=min((r["carry_clearance_m"] for r in ok), default=None),
        max_drift_m=max((r["carry_drift_m"] for r in ok), default=None),
        placement_p95_m=float(np.percentile([r["final_error_m"] for r in ok], 95))
        if ok
        else None,
    )
    seal(args.output, canonical(dict(**summary, rows=rows)) + b"\n")
    print(canonical(summary).decode())
    if (
        summary["nominal_unintended_contact"]
        or summary["bad_completions"]
        or len(ok) < 0.90 * len(nominal)
        or summary["injected"] < len(faults)
        or summary["timestep_mismatch"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
