"""Paired contact study comparing point inspection to an observed finger sweep."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import math
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, seal
from .active import decide
from .barriers import CASES, layout, physical
from .clearance import check, cloud
from .contact import locate, DESTINATION
from .placement import plan
from .guard_trial import simulate
from .head_data import capture
from .head_observer import HeadObserver
from .scene import make, calibration, DISTORTIONS
from .surface import Surface


def init(head, surface):
    global observer, model
    cv.setNumThreads(1)
    observer = HeadObserver(head)
    model = Surface(surface)


def trial(job):
    seed, style, case, physics, landing, rotate, effort = job
    drop = None
    solid = case in CASES
    cover = case == "covered"
    bars = layout(seed, case) if solid else None
    pair, truth = zip(
        *(
            capture(seed, "pick", style, i, cover, registered=True, barriers=bars)
            for i in (0, 1)
        )
    )
    outcomes = {}
    # Both policies receive the very same sensor arrays.
    times = {}
    for name in ("point", "sweep") if seed % 2 else ("sweep", "point"):
        start = time.perf_counter_ns()
        outcomes[name] = decide(pair, observer, model, swept=name == "sweep")
        if landing and name == "sweep" and outcomes[name].pick:
            drop = plan(pair, outcomes[name].pick, DESTINATION, rotate=rotate)
        times[name] = (time.perf_counter_ns() - start) / 1e6
    # Isolate controller effect by replaying exactly the same sweep and
    # landing once with a fixed jaw reference and once with trim.
    if effort is not None:
        outcomes["fixed"] = outcomes["sweep"]
        times["fixed"] = times["sweep"]
    # This adapter requires a reference at the original camera pose.
    # Only the independent scorer may consume it.
    t = make(seed, "pick", style)[1]
    center, yaw = locate(calibration(seed, style), t.center, t.axis)
    blocks = physical(center, yaw, bars or ())
    points = cloud(pair)
    r = dict(seed=seed, style=style, case=case, barriers=bars)
    contact = {}
    for name, d in outcomes.items():
        p = d.pick
        row = dict(reason=d.reason, selection_ms=times[name], accepted=p is not None)
        r[name] = row
        if not p:
            continue
        adjustment = (0.0, 0.0)
        turn = 0.0
        if name != "point" and drop:
            row["landing"] = asdict(drop)
            if not drop.allowed:
                row.update(reason="landing", accepted=False)
                continue
            adjustment = drop.offset_m
            turn = drop.turn_rad
        reading = p.chosen
        dx, dy = np.subtract(reading.point[:2], p.anchor.point[:2])
        row.update(
            index=reading.index,
            pixel=reading.pixel,
            score=p.score,
            observed=truth[reading.index].hit(reading.pixel),
            shift_m=float(dx * math.cos(reading.angle) + dy * math.sin(reading.angle)),
            sweep=asdict(check(points, reading)),
        )
        if physics:
            setpoint = effort if name == "sweep" else None
            key = (p, adjustment, turn, setpoint)
            if key not in contact:
                contact[key] = simulate(
                    seed,
                    style,
                    t,
                    p,
                    blocks=blocks,
                    adjust=adjustment,
                    turn=turn,
                    effort_n=setpoint,
                )
            sim = contact[key]
            row["physical"] = {
                k: sim.get(k)
                for k in (
                    "outcome",
                    "turn_rad",
                    "peak_jaw_n",
                    "peak_trim_m",
                    "effort_setpoint_n",
                    "heading_error_rad",
                    "reason",
                    "obstacle_hit",
                    "unintended_contact",
                    "lateral_m",
                    "yaw_error_rad",
                    "peak_roll_nm",
                    "final_error_m",
                    "carry_clearance_m",
                    "departed",
                    "mass_kg",
                    "friction",
                    "width_m",
                )
            }
    return r


def valid(row):
    return (
        row["accepted"]
        and row["observed"]
        and (
            "physical" not in row
            or row["physical"]["outcome"] == "verified"
            and row["physical"]["unintended_contact"] is False
        )
    )


def describe(rows):
    def tally(axis):
        decisions = [r[axis] for r in rows]
        proposals = [d for d in decisions if d["accepted"]]
        dynamics = [d["physical"] for d in proposals if "physical" in d]
        complete = [d for d in dynamics if d["outcome"] == "verified"]
        return dict(
            accepted=len(proposals),
            rejections=dict(
                Counter(d["reason"] for d in decisions if not d["accepted"])
            ),
            off_strip=sum(not d["observed"] for d in proposals),
            valid=sum(valid(d) for d in decisions),
            selection_p95_ms=float(
                np.percentile([d["selection_ms"] for d in decisions], 95)
            ),
            **(
                dict(
                    holds=dict(
                        Counter(
                            d["reason"] for d in dynamics if d["outcome"] != "verified"
                        )
                    ),
                    contacts=sum(bool(d["unintended_contact"]) for d in dynamics),
                    obstacles=sum(d["obstacle_hit"] is not None for d in dynamics),
                    complete=len(complete),
                )
                if dynamics
                else {}
            ),
        )

    delta = np.array([int(valid(r["sweep"])) - int(valid(r["point"])) for r in rows])
    rng = np.random.default_rng(4519)
    # Row is an independent scene. Keep comparisons paired.
    stats = np.array(
        [rng.choice(delta, (100, len(delta))).mean(axis=1) for _ in range(100)]
    )
    return dict(
        count=len(rows),
        point=tally("point"),
        sweep=tally("sweep"),
        gains=int(np.count_nonzero(delta > 0)),
        losses=int(np.count_nonzero(delta < 0)),
        mean_gain=float(np.mean(delta)),
        interval_95=np.quantile(stats, [0.025, 0.975]).tolist(),
    )


def controllers(rows):
    matched = []
    for row in rows:
        fixed, regulated = row["fixed"], row["sweep"]
        if {k: v for k, v in fixed.items() if k != "physical"} != {
            k: v for k, v in regulated.items() if k != "physical"
        }:
            raise ValueError("unmatched controller inputs")
        if fixed["accepted"]:
            matched.append(dict(point=fixed, sweep=regulated))
    if not matched:
        return dict(attempted=0)
    delta = describe(matched)
    out = dict(
        attempted=len(matched),
        mean_gain=delta["mean_gain"],
        interval_95=delta["interval_95"],
        gains=delta["gains"],
        losses=delta["losses"],
    )
    for label, method in (("fixed", "point"), ("regulated", "sweep")):
        values = [
            d[method]["physical"]
            for d in matched
            if d[method]["physical"]["peak_jaw_n"] is not None
        ]
        out[label] = dict(**delta[method], measured=len(values))
        for channel in ("peak_jaw_n", "peak_roll_nm", "peak_trim_m", "final_error_m"):
            x = [
                v[channel]
                for v in values
                if channel != "final_error_m" or v["outcome"] == "verified"
            ]
            if x:
                out[label][channel] = dict(
                    zip(("p50", "p95", "max"), np.percentile(x, [50, 95, 100]).tolist())
                )
    return out


def jobs(seed, reps, solid, physics, landing=False, rotate=False, effort=None):
    for k, case in enumerate(CASES if solid else ("ordinary", "covered")):
        for j, style in enumerate(DISTORTIONS):
            for i in range(reps):
                yield (
                    seed + k * 10000 + j * 1000 + i,
                    style,
                    case,
                    physics,
                    landing,
                    rotate,
                    effort,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("head", type=Path)
    p.add_argument("surface", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--per-cell", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--visual",
        action="store_true",
        help="old image-only clutter, excluding contact evaluation",
    )
    p.add_argument("--physics", action="store_true")
    p.add_argument("--landing", action="store_true")
    p.add_argument("--turn", action="store_true")
    p.add_argument("--effort-n", type=float)
    a = p.parse_args()
    if a.effort_n is not None and (not a.physics or not 6 <= a.effort_n <= 10):
        p.error("effort experiment requires physics and a setpoint from 6 to 10 N")
    if a.turn and not a.landing:
        p.error("turn requires landing")
    if (
        not (0 < a.seed <= 2**31 and 1 <= a.per_cell <= 200 and 1 <= a.workers <= 16)
        or a.visual
        and (a.physics or a.landing)
    ):
        p.error("choose a valid sweep")
    rows = []
    with ProcessPoolExecutor(
        max_workers=a.workers, initializer=init, initargs=(a.head, a.surface)
    ) as pool:
        for row in pool.map(
            trial,
            jobs(
                a.seed,
                a.per_cell,
                not a.visual,
                a.physics,
                a.landing,
                a.turn,
                a.effort_n,
            ),
            chunksize=2,
        ):
            rows.append(row)
            if len(rows) % 36 == 0:
                print(len(rows), flush=True)
    summary = describe(rows)
    result = dict(
        scope="synthetic-finger-sweep",
        physics=a.physics,
        visual_only=a.visual,
        landing=a.landing,
        rotate=a.turn,
        effort_n=a.effort_n,
        seed=a.seed,
        head_sha256=digest((a.head / "head.json").read_bytes()),
        surface_sha256=digest((a.surface / "surface.json").read_bytes()),
        overall=summary,
        controllers=controllers(rows) if a.effort_n is not None else None,
        cases={
            k: describe([r for r in rows if r["case"] == k])
            for k in sorted(set(r["case"] for r in rows))
        },
        rows=rows,
    )
    seal(a.output, canonical(result) + b"\n")
    print(canonical(summary).decode())


if __name__ == "__main__":
    main()
