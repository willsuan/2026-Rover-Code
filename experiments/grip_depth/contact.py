"""Evaluate a frozen inspector in a separate, purely virtual contact experiment.

The inspector has no knowledge of physical truth. Only the experiment builds a
free rigid-body proxy, scores the selected point and tallies wrong-tool proposals.
"""

from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

import cv2 as cv
import numpy as np

from .center import recenter
from .proposal import propose
from .scene import calibration, make, DISTORTIONS, KNOWN, UNSEEN
from .shadow import OfflineEnsemble

from rover_replay.manip.gripper import TABLE, HEIGHT
from rover_replay.manip.pick_trial import transfer
from rover_replay.records import canonical, digest, seal


DESTINATION = (0.49, -0.126, TABLE + HEIGHT)


def setup(models):
    global inspector
    cv.setNumThreads(1)
    inspector = OfflineEnsemble(models)


def locate(rig, point, axis):
    """Registration to a known level workplane. No access to the object's pose."""
    if point is None or axis is None:
        raise ValueError("missing_point")
    u, v, z = map(float, rig.table_point(point))
    x, y, w = map(float, rig.table_direction(axis))
    if not 0.010 <= z <= 0.055 or abs(w) > 0.20 or not 0.96 <= math.hypot(x, y) <= 1.01:
        raise ValueError("off_plane")
    return (0.500 + u, 0.083 + v, TABLE + HEIGHT), math.atan2(y, x)


def observe(view):
    p = propose(view)
    if p.pixel is None:
        return p, None, False
    _, model = inspector.infer(p.patch)
    score = model + 18.0 * (p.score - 0.75)
    return p, float(score), bool(score >= inspector.thresholds["strict"]["joint"])


def evaluate(job):
    seed, style, negative, profiles = job
    # Matched negative view is evaluated even on a rejected positive.
    _, wrong_score, wrong = observe(make(seed, negative, style)[0])
    rig = calibration(seed, style)
    view, truth = make(seed, "pick", style)
    p, score, accepted = observe(view)
    record = dict(
        seed=seed,
        style=style,
        negative=negative,
        negative_score=wrong_score,
        wrong_tool=wrong,
        score=score,
        accepted=accepted,
        runs={},
    )
    if not accepted:
        return record
    center = recenter(view, p)
    # Only the independent plant and scorer see the hidden geometry.
    source, axis = locate(rig, truth.center, truth.axis)
    r = np.random.default_rng(1763 + seed)
    kg = float(r.uniform(0.145, 0.222))
    mu = float(r.uniform(0.58, 1.0))
    for profile in profiles:
        choice = p if profile == "original" else center
        try:
            estimate, angle = locate(rig, choice.point_m, p.direction)
            direction = math.remainder(angle, math.pi)
            result = transfer(
                seed,
                source,
                axis,
                truth.width_m,
                kg,
                mu,
                estimate,
                direction,
                DESTINATION,
                speed=profile in ("velocity", "feedback", "higher"),
                stabilize=profile in ("feedback", "higher"),
                stand=0.108 if profile == "higher" else 0.083,
            )
        except ValueError as exc:
            if str(exc) not in (
                "missing_point",
                "off_plane",
                "bench_bounds",
                "outside_fixture",
                "blocked_fixture",
            ):
                raise
            result = dict(outcome="abstained", reason=str(exc))
        result["visible_strip"] = truth.hit(choice.pixel)
        record["runs"][profile] = result
    return record


def summarize(rows, profiles):
    accepted = [r for r in rows if r["accepted"]]
    results = {}
    for profile in profiles:
        attempts = [r["runs"][profile] for r in accepted]
        good = [a for a in attempts if a["outcome"] == "verified"]
        results[profile] = dict(
            success=len(good),
            skipped=len(rows) - len(attempts),
            false_placement=sum(not a["visible_strip"] for a in good),
            wrong_contact=sum(bool(a.get("unintended_contact")) for a in attempts),
            reasons=Counter(a["reason"] for a in attempts if a["reason"]),
            median_s=float(np.median([a["elapsed_ms"] for a in good])) / 1000
            if good
            else None,
            roll_peak_p95_nm=float(np.percentile([a["peak_roll_nm"] for a in good], 95))
            if good and "peak_roll_nm" in good[0]
            else None,
            max_track_rad=max((a["tracking_rad"] for a in good), default=None),
            min_carry_m=min((a["carry_clearance_m"] for a in good), default=None),
            p95_placement_m=float(np.percentile([a["final_error_m"] for a in good], 95))
            if good
            else None,
        )

    def flags(profile):
        return np.array(
            [
                int(r["accepted"] and r["runs"][profile]["outcome"] == "verified")
                for r in rows
            ]
        )

    baseline = flags(profiles[0])
    rng = np.random.default_rng(816902)
    comparisons = {}
    for profile in profiles[1:]:
        diff = flags(profile) - baseline
        # Equal group sizes. Preserve all paired outcomes within appearance.
        means = []
        for group in DISTORTIONS:
            subset = diff[[r["style"] == group for r in rows]]
            if len(subset):
                means.append(rng.choice(subset, size=(5000, len(subset))).mean(axis=1))
        comparisons[profile] = dict(
            gains=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            mean=float(diff.mean()),
            paired_interval_95=np.percentile(
                np.mean(means, axis=0), [2.5, 97.5]
            ).tolist(),
        )
    return dict(
        pairs=len(rows),
        accepted=len(accepted),
        wrong_tool=sum(r["wrong_tool"] for r in rows),
        profiles=results,
        relative_to=profiles[0],
        comparisons=comparisons,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=73480)
    p.add_argument("--per-style", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--profiles",
        nargs="+",
        choices=("original", "centered", "velocity", "feedback", "higher"),
        default=("original", "centered", "velocity", "feedback", "higher"),
    )
    args = p.parse_args()
    if args.seed < 0 or not 1 <= args.workers <= 12 or not 1 <= args.per_style <= 1000:
        p.error("invalid sweep settings")
    profiles = tuple(args.profiles)
    if len(set(profiles)) != len(profiles):
        p.error("duplicate profiles")
    jobs = []
    rng = np.random.default_rng(args.seed)
    for j, style in enumerate(DISTORTIONS):
        labels = KNOWN + UNSEEN
        order = rng.permutation(labels * math.ceil(args.per_style / len(labels)))
        for k in range(args.per_style):
            jobs.append((args.seed + 10000 * j + k, style, str(order[k]), profiles))
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=setup, initargs=(args.models,)
    ) as pool:
        rows = list(pool.map(evaluate, jobs))
    summary = dict(
        scope="synthetic-only-free-tool-proxy",
        seed=args.seed,
        inspector_sha256=digest((args.models / "models.json").read_bytes()),
        **summarize(rows, profiles),
    )
    seal(args.output, canonical(dict(**summary, rows=rows)) + b"\n")
    print(canonical(summary).decode())


if __name__ == "__main__":
    main()
