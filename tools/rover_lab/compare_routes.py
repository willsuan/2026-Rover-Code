"""Compare two prism detectors in closed loop, with per-frame laptop timings."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import platform
import time
from unittest.mock import patch

import cv2
import numpy as np

from perception.post_prism import observe_prism
from rover_replay import post_lock
from rover_replay.records import canonical, natural, seal
from rover_replay.route_trial import FAULTS, run_route


def pair(job):
    seed, fault = job
    cv2.setNumThreads(1)
    row = {}
    for enabled in (True, False) if seed % 2 else (False, True):
        timings = []

        def measured(*args):
            start = time.perf_counter_ns()
            try:
                return observe_prism(*args, rescan=enabled)
            finally:
                timings.append(time.perf_counter_ns() - start)

        # Process-local test interception leaves the operational tape/profile fixed.
        with patch.object(post_lock, "observe_prism", measured):
            result = run_route(seed, fault)
        row["rescan" if enabled else "native"] = dict(
            summary=result.summary, frame_ns=timings
        )
    return row


def report(rows):
    trials = [r for r in rows if r["rescan"]["summary"]["fault"] == "none"]

    def score(key):
        data = [r[key]["summary"] for r in rows]
        good = [
            v
            for v in data
            if v["fault"] == "none" and v["verified"] and v["independent_in_band"]
        ]
        failures = [
            v
            for v in data
            if v["false_green"]
            or v["resume_ticks"]
            or v["blind_ticks"]
            or v["contact"]
            or (v["fault"] not in ("none", "jump") and v["verified"])
        ]
        times = np.array([v for r in rows for v in r[key]["frame_ns"]]) * 1e-6
        return dict(
            verified=len(good),
            missing=sum(v["trigger_ms"] is None and v["fault"] != "none" for v in data),
            prohibited_runs=len(failures),
            frames=len(times),
            ms_p50_p95_p99_max=np.percentile(times, [50, 95, 99, 100]).tolist()
            if len(times)
            else [],
            over_50_ms=int(np.sum(times > 50)),
            gap_range_m=[
                min(v["final_gap_m"] for v in good),
                max(v["final_gap_m"] for v in good),
            ]
            if good
            else [],
        )

    diff = np.array(
        [
            int(r["rescan"]["summary"]["verified"])
            - int(r["native"]["summary"]["verified"])
            for r in trials
        ]
    )
    resamples = (
        np.random.default_rng(27156).choice(diff, (10000, len(diff))).mean(axis=1)
    )
    return dict(
        scope="synthetic-post-recovery",
        python=platform.python_version(),
        opencv=cv2.__version__,
        numpy=np.__version__,
        trials=len(trials),
        faults=len(rows) - len(trials),
        native=score("native"),
        rescan=score("rescan"),
        recovered=int((diff > 0).sum()),
        lost=int((diff < 0).sum()),
        gain=float(diff.mean()),
        interval_95=np.quantile(resamples, [0.025, 0.975]).tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=621410)
    p.add_argument("--count", type=int, default=40)
    p.add_argument("--fault-seeds", type=int, default=2)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    natural(a.count, 1, 3000)
    natural(a.fault_seeds, 0, min(50, a.count))
    natural(a.seed, 1, 2**31 - a.count)
    natural(a.workers, 1, 16)
    jobs = [(a.seed + i, "none") for i in range(a.count)] + [
        (a.seed + i, x) for i in range(a.fault_seeds) for x in FAULTS[1:]
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for row in pool.map(pair, jobs):
            rows.append(row)
            if len(rows) % 25 == 0:
                print(len(rows), flush=True)
    results = report(rows)
    seal(a.output, canonical(dict(**results, rows=rows)) + b"\n")
    print(canonical(results).decode())
    if any(
        results[k][m]
        for k in ("native", "rescan")
        for m in ("missing", "prohibited_runs")
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
