"""Paired delivery height experiment with identical vehicle and payload inputs."""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from rover_replay.mobile import trial
from rover_replay.records import canonical, seal


def compare(job):
    seed, experiment = job
    cv.setNumThreads(1)
    runs = {}
    for adjust in (False, True) if seed % 2 == 0 else (True, False):
        t = trial(
            seed,
            adapt=adjust or experiment == "descent",
            gentle=adjust and experiment != "height",
        )
        runs["observed" if adjust else "fixed"] = t
    a, b = runs["fixed"], runs["observed"]
    if a["route"] != b["route"] or a["samples_sha256"] != b["samples_sha256"]:
        raise ValueError("pre-placement inputs diverged")
    if experiment == "descent" and a["seat_m"] != b["seat_m"]:
        raise ValueError("height changed")
    return runs


def summary(rows, experiment="height"):
    def score(key):
        data = [r[key] for r in rows]
        success = [t for t in data if t["verified"]]
        peaks = [t["peak_deck_n"] for t in data if t["peak_deck_n"] is not None]
        return dict(
            verified=len(success),
            median_ms=float(np.median([t["elapsed_ms"] for t in success]))
            if success
            else None,
            descents=len(peaks),
            deck_p95_n=float(np.percentile(peaks, 95)) if peaks else None,
            peak_deck_n=max(peaks, default=None),
            unsafe=sum(t["unsafe"] for t in data),
            tracking_holds=sum(t["reason"] == "tracking" for t in data),
            placement_p95_m=float(
                np.percentile([t["final_error_m"] for t in success], 95)
            )
            if success
            else None,
            peak_error_p95_rad=float(
                np.percentile([t["tracking_rad"] for t in data], 95)
            ),
            max_seat_m=max(t["seat_m"] for t in data),
        )

    diff = np.array(
        [int(r["observed"]["verified"]) - int(r["fixed"]["verified"]) for r in rows]
    )
    draws = np.random.default_rng(95430).choice(diff, (10000, len(diff))).mean(axis=1)
    paired = [r for r in rows if all(x["verified"] for x in r.values())]
    changes = [r["observed"]["peak_deck_n"] - r["fixed"]["peak_deck_n"] for r in paired]
    return dict(
        scope="synthetic-paired-mobile",
        experiment=experiment,
        matched_completions=len(paired),
        reduced_force=sum(change < 0 for change in changes),
        median_peak_change_n=float(np.median(changes)) if changes else None,
        median_time_change_ms=float(
            np.median(
                [r["observed"]["elapsed_ms"] - r["fixed"]["elapsed_ms"] for r in paired]
            )
        )
        if changes
        else None,
        pairs=len(rows),
        fixed=score("fixed"),
        observed=score("observed"),
        gains=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
        gain=float(diff.mean()),
        interval_95=np.quantile(draws, [0.025, 0.975]).tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=94271)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--experiment", choices=["height", "descent", "both"], default="height"
    )
    args = p.parse_args()
    if not (1 <= args.count <= 1000 and 1 <= args.workers <= 16):
        p.error("bounds")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for item in pool.map(
            compare,
            ((s, args.experiment) for s in range(args.seed, args.seed + args.count)),
        ):
            rows.append(item)
            if len(rows) % 10 == 0:
                print(len(rows), flush=True)
    report = summary(rows, args.experiment)
    seal(args.output, canonical(dict(**report, rows=rows)) + b"\n")
    print(canonical(report).decode())
    if report["observed"]["unsafe"] or report["fixed"]["unsafe"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
