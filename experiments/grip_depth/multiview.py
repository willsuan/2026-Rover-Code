"""Compare an initial observation with multiple calibrated synthetic views."""

from __future__ import annotations
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import argparse
import math
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, seal
from rover_replay.manip.pick_trial import transfer
from .center import recenter
from .scene import calibration, make, DISTORTIONS, KNOWN, UNSEEN
from .contact import locate, observe, setup, DESTINATION


@dataclass(frozen=True)
class Reading:
    index: int
    point: tuple[float, float, float]
    angle: float
    score: float
    pixel: tuple[int, int]


def inspect(view, rig, index):
    proposed, score, eligible = observe(view)
    if not eligible:
        return None
    center = recenter(view, proposed)
    try:
        point, angle = locate(rig, center.point_m, proposed.direction)
    except ValueError:
        return None
    return Reading(index, point, angle, score, center.pixel)


def agree(a, b):
    return (
        math.dist(a.point, b.point) <= 0.020
        and abs(math.remainder(a.angle - b.angle, 2 * math.pi)) <= 0.115
    )


def choose(readings, method):
    """Select one actual observation to retain a traceable supporting pixel."""
    if method == "first":
        return readings[0]
    present = [r for r in readings if r is not None]
    if not present:
        return None
    if method == "revisit":
        return present[0]
    if method not in ("best", "two"):
        raise ValueError("view_rule")

    def quality(a):
        neighbors = [b for b in present if agree(a, b)]
        return len(neighbors), a.score, -a.index

    chosen = max(present, key=quality)
    count = quality(chosen)[0]
    if (len(present) > 1 or method == "two") and count < 2:
        return None
    return chosen


def view_set(seed, label, style):
    views = []
    truth = []
    for index in range(3):
        view, t = make(seed, label, style, index)
        views.append(inspect(view, calibration(seed, style, index), index))
        truth.append(t)
    return views, truth


def episode(settings):
    seed, style, label, methods, physics = settings
    readings, truth = view_set(seed, "pick", style)
    negatives, _ = view_set(seed, label, style)
    targets = [choose(readings, key) for key in methods]
    errors = [choose(negatives, key) for key in methods]
    # All labels and independent state enter only here, after the selection.
    source, axis = locate(calibration(seed, style), truth[0].center, truth[0].axis)
    rng = np.random.default_rng(1763 + seed)
    kg = float(rng.uniform(0.145, 0.222))
    friction = float(rng.uniform(0.58, 1.0))
    simulations = {}
    outputs = {}
    for name, r, n in zip(methods, targets, errors):
        decision = dict(
            accepted=r is not None,
            wrong_tool=n is not None,
            index=r.index if r else None,
            views=(
                1 if name == "first" else r.index + 1 if name == "revisit" and r else 3
            ),
        )
        outputs[name] = decision
        if r is None:
            continue
        lateral = -(r.point[0] - source[0]) * math.sin(axis) + (
            r.point[1] - source[1]
        ) * math.cos(axis)
        angle = math.remainder(r.angle - axis, math.pi)
        decision.update(
            on_strip=truth[r.index].hit(r.pixel), lateral_m=lateral, angle_rad=angle
        )
        if not physics or r.index in simulations:
            continue
        try:
            outcome = transfer(
                seed,
                source,
                axis,
                truth[0].width_m,
                kg,
                friction,
                r.point,
                math.remainder(r.angle, math.pi),
                DESTINATION,
                speed=True,
                stabilize=True,
                stand=0.108,
            )
        except ValueError as e:
            if str(e) not in ("outside_fixture", "bench_bounds", "blocked_fixture"):
                raise
            outcome = dict(outcome="abstained", reason=str(e))
        simulations[r.index] = outcome
    return dict(
        seed=seed,
        style=style,
        negative=label,
        results=outputs,
        readings=[asdict(r) if r else None for r in readings],
        negatives=[asdict(r) if r else None for r in negatives],
        simulations={str(k): v for k, v in simulations.items()},
    )


def summarize(rows, methods, physics):
    results = {}
    for name in methods:
        group = [r["results"][name] for r in rows]
        good = [g for g in group if g["accepted"]]
        summary = dict(
            accepted=len(good),
            missed=len(group) - len(good),
            wrong_tool=sum(g["wrong_tool"] for g in group),
            off_strip=sum(not g["on_strip"] for g in good),
            positive_views_mean=float(np.mean([g["views"] for g in group])),
            p95_m=float(np.percentile([abs(g["lateral_m"]) for g in good], 95))
            if good
            else None,
            p95_deg=float(
                np.degrees(np.percentile([abs(g["angle_rad"]) for g in good], 95))
            )
            if good
            else None,
        )
        if physics:
            sims = [
                r["simulations"][str(g["index"])]
                for r, g in zip(rows, group)
                if g["accepted"]
            ]
            complete = [s for s in sims if s["outcome"] == "verified"]
            summary.update(
                completed=len(complete),
                holds=Counter(s["reason"] for s in sims if s["reason"]),
                off_strip_completions=sum(
                    not g["on_strip"] and s["outcome"] == "verified"
                    for g, s in zip(good, sims)
                ),
                peak_torque_nm=max((s["peak_roll_nm"] for s in complete), default=None),
                peak_error_rad=max((s["tracking_rad"] for s in complete), default=None),
                p95_place_m=float(
                    np.percentile([s["final_error_m"] for s in complete], 95)
                )
                if complete
                else None,
                unintended_contact=sum(bool(s.get("unintended_contact")) for s in sims),
            )
        results[name] = summary
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=705223)
    p.add_argument("--per-style", type=int, default=90)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--physics", action="store_true")
    p.add_argument(
        "--methods",
        nargs="+",
        choices=("first", "revisit", "best", "two"),
        default=("first", "revisit", "best", "two"),
    )
    args = p.parse_args()
    if (
        args.seed < 0
        or not 1 <= args.workers <= 12
        or not 1 <= args.per_style <= 1000
        or len(set(args.methods)) != len(args.methods)
    ):
        p.error("invalid sweep settings")
    jobs = []
    rng = np.random.default_rng(args.seed)
    for j, style in enumerate(DISTORTIONS):
        labels = KNOWN + UNSEEN
        order = rng.permutation(labels * math.ceil(args.per_style / len(labels)))
        for k in range(args.per_style):
            jobs.append(
                (
                    args.seed + 10000 * j + k,
                    style,
                    str(order[k]),
                    args.methods,
                    args.physics,
                )
            )
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=setup, initargs=(args.models,)
    ) as pool:
        rows = list(pool.map(episode, jobs, chunksize=2))
    summary = dict(
        scope="synthetic-multiview",
        seed=args.seed,
        pairs=len(rows),
        contact=args.physics,
        inspector_sha256=digest((args.models / "models.json").read_bytes()),
        results=summarize(rows, args.methods, args.physics),
    )
    seal(args.output, canonical(dict(**summary, rows=rows)) + b"\n")
    print(canonical(summary).decode())


if __name__ == "__main__":
    main()
