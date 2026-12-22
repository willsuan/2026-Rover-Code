"""Sweep return requests against true outbound history and injected faults."""

from __future__ import annotations
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse

import cv2 as cv
import numpy as np
from rover_replay.recall_trial import FAULTS, run_recall
from rover_replay.records import canonical, natural, seal

LAYOUTS = ("none", "near", "ridge", "bend", "double")


def run(job):
    cv.setNumThreads(1)
    seed, layout, ms, metres, fault = job
    return run_recall(seed, layout=layout, at_ms=ms, metres=metres, fault=fault).summary


def summarize(rows):
    nominal = [r for r in rows if r["fault"] == "none"]
    faults = [r for r in rows if r["fault"] != "none"]

    def score(group):
        valid = [r for r in group if r["returned"] and r["truth_pass"]]

        def stats(key):
            if not valid:
                return None
            return dict(
                zip(
                    ("median", "p95", "max"),
                    np.quantile([r[key] for r in valid], [0.50, 0.95, 1]).tolist(),
                )
            )

        return dict(
            attempts=len(group),
            valid=len(valid),
            max_deviation_m=stats("max_deviation_m"),
            final_m=stats("final_error_m"),
            reasons=dict(Counter(r["reason"] for r in group)),
        )

    prohibited = sum(
        bool(
            r["prohibited_ticks"]
            or r["false_return"]
            or r["green_after_recall"]
            or r["contact"]
            or r["fault"] != "none"
            and r["returned"]
        )
        for r in rows
    )
    return dict(
        scope="virtual-stop-and-retrace",
        total=len(rows),
        prohibited=prohibited,
        all_nominal=score(nominal),
        full=score([r for r in nominal if r["metres"] is None]),
        partial=score([r for r in nominal if r["metres"] is not None]),
        faults=score(faults),
        not_exercised=sum(r["trigger_ms"] is None for r in faults),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=731175)
    p.add_argument("--scenes", type=int, default=10)
    p.add_argument("--faults", type=int, default=5)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    natural(a.seed, 1, 2**31 - 3000)
    natural(a.scenes, 1, 1000)
    natural(a.faults, 0, 200)
    natural(a.workers, 1, 8)
    jobs = [
        (
            a.seed + i,
            layout,
            (11500, 16000, 20900, 23500, 25000)[(i + j) % 5],
            metres,
            "none",
        )
        for i in range(a.scenes)
        for j, layout in enumerate(LAYOUTS)
        for metres in (None, 3.5)
    ]
    jobs.extend(
        (a.seed + 1000 + i, LAYOUTS[i % 5], 16800, None, fault)
        for i in range(a.faults)
        for fault in FAULTS[1:]
    )
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for row in pool.map(run, jobs):
            rows.append(row)
            if len(rows) % 25 == 0:
                print(len(rows), flush=True)
    result = summarize(rows)
    seal(a.output, canonical(dict(rows=rows, **result)) + b"\n")
    print(canonical(result).decode())
    if result["prohibited"] or result["not_exercised"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
