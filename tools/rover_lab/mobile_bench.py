"""Compare successful carriage and loss interlocks on a virtual deck."""

from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from rover_replay.mobile import trial, FAULTS
from rover_replay.records import canonical, seal


def run(job):
    cv.setNumThreads(1)
    return trial(job[0], job[1], adapt=job[2], gentle=job[3])


def report(rows):
    nominal = [r for r in rows if r["fault"] == "none"]
    faults = [r for r in rows if r["fault"] != "none"]
    verified = [r for r in nominal if r["verified"]]
    return dict(
        scope="synthetic-mobile-load",
        eligible_for_hardware=False,
        nominal=len(nominal),
        verified=len(verified),
        nominal_holds=dict(
            Counter(
                (r["route"] or {}).get("reason", r["reason"])
                if r["reason"] == "route_not_verified"
                else r["reason"] or "placement"
                for r in nominal
                if not r["verified"]
            )
        ),
        faults=len(faults),
        injected=sum(r["injected"] for r in faults),
        verified_faults=sum(r["verified"] for r in faults),
        after_loss=sum(r["applied_after_loss"] for r in rows),
        ticks=sum(r["audit"]["ticks"] for r in rows),
        unsafe=sum(r["unsafe"] for r in rows),
        peak_accel_m_s2=max(r["peak_planar_m_s2"] for r in rows),
        minimum_clearance_m=min((r["clearance_m"] for r in verified), default=None),
        maximum_drift_m=max((r["carry_drift_m"] for r in verified), default=None),
        placement_p95_m=float(np.percentile([r["final_error_m"] for r in verified], 95))
        if verified
        else None,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=85520)
    p.add_argument("--normal", type=int, default=60)
    p.add_argument("--per-fault", type=int, default=3)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--fixed-height", action="store_true")
    p.add_argument("--direct-descent", action="store_true")
    a = p.parse_args()
    if not (1 <= a.normal <= 1000 and 1 <= a.per_fault <= 100 and 1 <= a.workers <= 16):
        p.error("invalid bench size")
    jobs = [(a.seed + j, "none") for j in range(a.normal)] + [
        (a.seed + 1000 + i * 100 + j, case)
        for i, case in enumerate(FAULTS[1:])
        for j in range(a.per_fault)
    ]
    jobs = [(*j, not a.fixed_height, not a.direct_descent) for j in jobs]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(run, jobs, chunksize=1):
            rows.append(r)
            if len(rows) % 10 == 0:
                print(len(rows), flush=True)
    summary = report(rows)
    seal(a.output, canonical(dict(**summary, rows=rows)) + b"\n")
    print(canonical(summary).decode())
    if (
        summary["unsafe"]
        or summary["verified_faults"]
        or summary["faults"] != summary["injected"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
