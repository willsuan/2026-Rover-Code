"""Compare continuous C2, required C2, and bounded onboard post attempts."""

from __future__ import annotations
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import cv2 as cv
from rover_replay.route_trial import run_route
from rover_replay.records import canonical, natural, seal
from rover_replay.shadow_trial import PROFILES


BASE = ("off", "required", "bounded", "flapping")
CHALLENGES = tuple(x for x in PROFILES if x not in BASE)
LAYOUTS = ("none", "near", "ridge", "bend", "double")


def one(job):
    seed, layout, mode = job
    cv.setNumThreads(1)
    result = run_route(seed, layout=layout, mapping=True, supervision=mode)
    return dict(mode=mode, **result.summary)


def summarize(rows):
    parts = {}
    prohibited = 0
    for mode in PROFILES:
        group = [r for r in rows if r["mode"] == mode]
        if not group:
            continue
        completed = sum(r["verified"] for r in group)
        shadow = [r["supervision"] for r in group if mode != "off"]
        parts[mode] = dict(
            verified=completed,
            attempts=len(group),
            first_loss_observed=sum(r["loss_ms"] is not None for r in shadow),
            challenge_reached=sum(r["challenge_ms"] is not None for r in shadow),
            requested_while_unreachable=sum(
                r["moving_request_unreachable_ticks"] for r in shadow
            ),
            holds=dict(Counter(r["reason"] for r in group if not r["verified"])),
        )
        prohibited += sum(
            bool(
                r["false_green"]
                or r["contact"]
                or r["blind_ticks"]
                or r["resume_ticks"]
                or (
                    r["verified"]
                    and (
                        not r["independent_in_band"]
                        or mode not in ("off", "bounded", "flapping")
                    )
                )
                or r.get("supervision", {}).get("prohibited_ticks", 0)
            )
            for r in group
        )
    pairs = {(r["seed"], r["layout"], r["mode"]): r for r in rows}
    if len(pairs) != len(rows):
        raise ValueError("duplicate case")
    paired = []
    for seed, layout, mode in pairs:
        if mode != "off":
            continue
        base, _, bounded, flap = (pairs[seed, layout, v] for v in BASE)
        paired.append(
            [
                base["verified"],
                bounded["verified"],
                flap["verified"],
                all(
                    (r["elapsed_ms"], r["final_gap_m"], r["minimum_clearance_m"])
                    == (
                        base["elapsed_ms"],
                        base["final_gap_m"],
                        base["minimum_clearance_m"],
                    )
                    for r in (bounded, flap)
                ),
            ]
        )
    return dict(
        scope="synthetic-c2-shadow",
        opencv=cv.__version__,
        by_mode=parts,
        total=len(rows),
        paired=len(paired),
        identical_timing_gap_clearance=sum(p[3] for p in paired),
        challenges=sum(r["mode"] in CHALLENGES for r in rows),
        prohibited=prohibited,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=730355)
    p.add_argument("--scenes", type=int, default=20)
    p.add_argument("--faults", type=int, default=5)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    natural(a.seed, 1, 2**31 - 3000)
    natural(a.scenes, 1, 1000)
    natural(a.faults, 0, 200)
    natural(a.workers, 1, 8)
    jobs = [
        (a.seed + i, layout, mode)
        for i in range(a.scenes)
        for layout in LAYOUTS
        for mode in BASE
    ]
    jobs.extend(
        (a.seed + 1000 + i, LAYOUTS[i % len(LAYOUTS)], mode)
        for i in range(a.faults)
        for mode in CHALLENGES
    )
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for row in pool.map(one, jobs):
            rows.append(row)
            if len(rows) % 40 == 0:
                print(len(rows), flush=True)
    out = summarize(rows)
    seal(a.output, canonical(dict(rows=rows, **out)) + b"\n")
    print(canonical({k: v for k, v in out.items() if k != "by_mode"}).decode())
    if out["prohibited"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
