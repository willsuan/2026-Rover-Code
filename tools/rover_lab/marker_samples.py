"""Paired full-frame ArUco sampling study. Isolated processes only."""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import time

import cv2 as cv
import numpy as np
from perception import post_prism, post_observation
from rover_replay import post_lock
from rover_replay.records import seal, natural, canonical
from rover_replay.route_trial import run_route, FAULTS

from contrast_trials import setup, CASES

LAYOUTS = ("none", "near", "ridge", "bend", "double")


@contextmanager
def sampler(count):
    natural(count, 4, 16)

    def detect(gray, window=13):
        aruco = cv.aruco
        dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
        normalized = cv.LUT(gray, post_observation._DECODE_LUT)
        p = aruco.DetectorParameters()
        p.adaptiveThreshWinSizeMin = p.adaptiveThreshWinSizeMax = window
        p.perspectiveRemovePixelPerCell = count
        corners, ids, _ = aruco.ArucoDetector(dictionary, p).detectMarkers(normalized)
        if ids is None:
            raise post_observation.Rejected("no_marker")
        return corners, np.asarray(ids).reshape(-1)

    with patch.object(post_prism, "_candidates", detect):
        yield


def route_pair(job):
    seed, layout, fault, cells = job
    cv.setNumThreads(1)
    row = dict(seed=seed, layout=layout, fault=fault)
    for count in (4, cells) if seed % 2 else (cells, 4):
        t = []
        failed = Counter()

        def timed(*args):
            before = time.perf_counter_ns()
            try:
                return post_prism.observe_prism(*args)
            except post_observation.Rejected as exc:
                failed[str(exc)] += 1
                raise
            finally:
                t.append(time.perf_counter_ns() - before)

        with sampler(count), patch.object(post_lock, "observe_prism", timed):
            result = run_route(seed, layout=layout, mapping=True, fault=fault)
        row["baseline" if count == 4 else "candidate"] = dict(
            result=result.summary, rejected=dict(failed), ns=t
        )
    return row


def route_summary(rows):
    def score(key):
        data = [row[key]["result"] for row in rows]
        times = np.asarray([t for row in rows for t in row[key]["ns"]]) * 1.0e-6
        reasons = Counter()
        for row in rows:
            reasons.update(row[key]["rejected"])
        return dict(
            verified=sum(r["verified"] for r in data if r["fault"] == "none"),
            prohibited=sum(
                bool(
                    r["false_green"]
                    or r["contact"]
                    or r["resume_ticks"]
                    or r["blind_ticks"]
                    or r["verified"]
                    and r["fault"] not in ("none", "jump")
                )
                for r in data
            ),
            missing=sum(r["fault"] != "none" and r["trigger_ms"] is None for r in data),
            frames=len(times),
            over50=int((times > 50).sum()),
            ms_p50_p95_p99_max=np.quantile(times, [0.5, 0.95, 0.99, 1]).tolist()
            if len(times)
            else None,
            rejected=dict(reasons),
        )

    by_seed = {}
    for row in rows:
        if row["fault"] != "none":
            continue
        by_seed.setdefault(row["seed"], []).append(
            int(row["candidate"]["result"]["verified"])
            - int(row["baseline"]["result"]["verified"])
        )
    diffs = np.array(list(by_seed.values()))
    means = diffs.mean(axis=1)
    draws = np.random.default_rng(77185).choice(means, (10000, len(means))).mean(axis=1)
    return dict(
        baseline=score("baseline"),
        candidate=score("candidate"),
        pairs=diffs.size,
        scenes=len(means),
        gains=int((diffs > 0).sum()),
        losses=int((diffs < 0).sum()),
        change=float(means.mean()),
        scene_interval=np.quantile(draws, [0.025, 0.975]).tolist(),
    )


def contrast_pair(job):
    seed, cells = job
    # The same generator recreates the exact paired image for each detector.
    rows = {}
    for count in (4, cells) if seed % 2 else (cells, 4):
        with sampler(count):
            for r in setup(seed):
                key = r["case"]
                rows.setdefault(key, dict(seed=seed, case=key))[
                    "baseline" if count == 4 else "candidate"
                ] = r["border"]
    return list(rows.values())


def contrast_summary(rows):
    out = {}
    for case in CASES:
        group = [r for r in rows if r["case"] == case]
        out[case] = {}
        for key in ("baseline", "candidate"):
            ok = [r[key] for r in group if r[key]["accepted"]]
            errors = [r["error_m"] for r in ok if r["error_m"] is not None]
            out[case][key] = dict(
                count=len(group),
                accepted=len(ok),
                p95_m=float(np.quantile(errors, 0.95)) if errors else None,
            )
    controls = [r for r in rows if r["case"] not in ("dim", "degraded")]
    return dict(
        by_case=out,
        controls=len(controls),
        wrong={
            k: sum(r[k]["accepted"] for r in controls)
            for k in ("baseline", "candidate")
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("routes", "contrast"))
    p.add_argument("output", type=Path)
    p.add_argument("--cells", type=int, default=8)
    p.add_argument("--seed", type=int, default=810078)
    p.add_argument("--scenes", type=int, default=20)
    p.add_argument("--faults", type=int, default=2)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    natural(args.seed, 1, 2**31 - 10000)
    natural(args.cells, 5, 16)
    natural(args.scenes, 1, 5000)
    natural(args.faults, 0, 50)
    natural(args.workers, 1, 8)
    if args.mode == "routes":
        jobs = [
            (args.seed + i, layout, "none", args.cells)
            for i in range(args.scenes)
            for layout in LAYOUTS
        ]
        jobs.extend(
            (args.seed + i + 5000, LAYOUTS[i % 5], fault, args.cells)
            for i in range(args.faults)
            for fault in FAULTS[1:]
        )
        sample, summary = route_pair, route_summary
    else:
        jobs = [(args.seed + i, args.cells) for i in range(args.scenes)]
        sample, summary = contrast_pair, contrast_summary
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, part in enumerate(pool.map(sample, jobs)):
            records.extend([part] if args.mode == "routes" else part)
            if (i + 1) % 25 == 0:
                print(i + 1, flush=True)
    result = dict(
        scope="synthetic-marker-sampling",
        mode=args.mode,
        opencv=cv.__version__,
        cells=args.cells,
        **summary(records),
    )
    seal(args.output, canonical(dict(**result, rows=records)) + b"\n")
    print(canonical(result).decode())
    if (
        args.mode == "routes"
        and any(
            result[k]["missing"] or result[k]["prohibited"]
            for k in ("baseline", "candidate")
        )
        or args.mode == "contrast"
        and any(result["wrong"].values())
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
