"""Replay seeded codes and explicit interruptions in the virtual panel."""

import argparse
from collections import Counter
import concurrent.futures as futures
from pathlib import Path
import string

import cv2 as cv
import numpy as np

from rover_replay.manip.key_trial import FAULTS, run
from rover_replay.records import canonical, seal


def case(params):
    cv.setNumThreads(1)
    return run(*params[:2], fault=params[2], dt=params[3], dense=params[4])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=43567)
    p.add_argument("--count", type=int, default=40)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--dense", action="store_true", help="stop at each original approach waypoint"
    )
    args = p.parse_args()
    if not 1 <= args.count <= 10000 or not 1 <= args.workers <= 12 or args.seed < 0:
        p.error("invalid trial settings")
    rng = np.random.default_rng(args.seed)
    jobs = []
    for i in range(args.count):
        letters = rng.choice(list(string.ascii_uppercase), 3 + (i % 4))
        if i % 5 == 0:
            letters[1] = letters[0]
        jobs.append(("".join(letters), args.seed + 1000 + i, "none", 0.002))
    jobs.extend([(code, seed, f, 0.001) for code, seed, f, _ in jobs[:4]])
    n = len(jobs)
    jobs.extend(
        [
            (code, seed, fault, 0.002)
            for code, seed, _, _ in jobs[:4]
            for fault in FAULTS[1:]
        ]
    )
    with futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(case, [(*job, args.dense) for job in jobs]))
    nominal = rows[: args.count]
    good = [r for r in nominal if r["outcome"] == "verified"]
    bad_contacts = [
        r["seed"]
        for r in rows
        if not r["code"].startswith("".join(c for _, c in r["contacts"]))
    ]
    wrong = [
        r["seed"]
        for r in rows
        if r["outcome"] == "verified"
        and (
            r["confirmed"] != r["code"]
            or r["fault"] != "none"
            or not all(s["released"] for s in r["strokes"])
            or "".join(c for _, c in r["contacts"]) != r["code"]
        )
    ]
    dt_mismatch = sum(
        (a["outcome"], a["confirmed"]) != (b["outcome"], b["confirmed"])
        for a, b in zip(nominal, rows[args.count : n])
    )
    summary = dict(
        scope="synthetic-panel-only",
        seed=args.seed,
        attempts=len(nominal),
        dense=args.dense,
        verified=len(good),
        switches=sum(len(r["contacts"]) for r in good),
        failures=Counter(r["reason"] for r in nominal if r["reason"]),
        fault_aborts=Counter(r["fault"] for r in rows[n:] if r["outcome"] == "aborted"),
        fault_attempts=len(rows[n:]),
        wrong_completion=wrong,
        wrong_contact=bad_contacts,
        cross_timestep=min(args.count, 4),
        timestep_disagreement=dt_mismatch,
        max_tracking_rad=max(r["peak_error_rad"] for r in rows),
        max_key_error_m=max(
            (o["max_key_error_m"] for r in nominal for o in r["observations"]),
            default=None,
        ),
        virtual_s_per_key_median=float(
            np.median([r["elapsed_ms"] / 1000 / len(r["code"]) for r in good])
        )
        if good
        else None,
    )
    seal(args.output, canonical(dict(**summary, rows=rows)) + b"\n")
    print(canonical(summary).decode())
    if (
        wrong
        or bad_contacts
        or dt_mismatch
        or len(good) < 0.90 * args.count
        or sum(summary["fault_aborts"].values()) < len(rows[n:])
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
