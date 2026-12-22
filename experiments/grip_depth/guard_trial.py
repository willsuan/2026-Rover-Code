"""Test a frozen visibility veto on an independent capture and contact split."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import argparse
import math

import numpy as np

from rover_replay.manip.pick_trial import transfer
from rover_replay.records import canonical, digest, seal
from .balance import offset_reading
from .contact import setup, locate, DESTINATION
from .multiview import inspect, Reading
from .scene import make, calibration, DISTORTIONS, KNOWN, UNSEEN
from .surface import Surface, crop


def init(models, guard):
    global surface
    setup(models)
    surface = Surface(guard)


@dataclass(frozen=True)
class Pick:
    anchor: Reading
    chosen: Reading
    score: float


def propose(view, rig, index):
    original = inspect(view, rig, index)
    if not original:
        return None, None
    offset = offset_reading(view, rig, original, 0.024)
    selected = offset or original
    try:
        proposed = Pick(
            original, selected, surface.score(crop(view, rig, selected.pixel))
        )
    except ValueError:
        return Pick(original, selected, -1.0e6), None
    if proposed.score >= surface.cutoff:
        return proposed, proposed
    # A rejected headward point cannot establish support at the old pixel.
    # Independently test the old pixel before asking for a different view.
    if offset:
        try:
            score = surface.score(crop(view, rig, original.pixel))
        except ValueError:
            score = -1.0e6
        if score >= surface.cutoff:
            return proposed, Pick(original, original, score)
    return proposed, None


def first_usable(seed, style, label, cover):
    raw = guarded = None
    truth = []
    for i in range(3):
        view, t = make(seed, label, style, i, cover=cover)
        primary, veto = propose(view, calibration(seed, style, i), i)
        truth.append(t)
        raw = raw or primary
        guarded = guarded or veto
        if guarded:
            break
    return (raw, guarded), truth


def simulate(
    seed,
    style,
    truth,
    pick,
    *,
    blocks=(),
    adjust=(0.0, 0.0),
    turn=0.0,
    effort_n=None,
    detail=False,
):
    """Score a frozen choice with the same sampled mechanics for each method."""
    r = pick.chosen
    rng = np.random.default_rng(1763 + seed)
    kg = float(rng.uniform(0.145, 0.222))
    mu = float(rng.uniform(0.58, 1.0))
    source, axis = locate(calibration(seed, style), truth.center, truth.axis)
    from .placement import adjustment

    off = tuple(a + d for a, d in zip(adjustment(pick, turn), adjust))
    try:
        result = transfer(
            seed,
            source,
            axis,
            truth.width_m,
            kg,
            mu,
            r.point,
            math.remainder(r.angle, math.pi),
            DESTINATION,
            speed=True,
            stabilize=True,
            stand=0.108,
            placement_offset=off,
            blocks=blocks,
            turn=turn,
            effort_n=effort_n,
            detail=detail,
        )
    except ValueError as e:
        if str(e) not in ("outside_fixture", "bench_bounds", "blocked_fixture"):
            raise
        result = dict(outcome="abstained", reason=str(e))
    return result


def episode(args):
    seed, style, negative, cover, physics = args
    positives, truth = first_usable(seed, style, "pick", cover)
    negatives, _ = first_usable(seed, style, negative, cover)
    # Label access and physics evaluation only after both policy decisions.
    sim = {}
    out = {}
    for method, pick, wrong in zip(("baseline", "guard"), positives, negatives):
        row = dict(wrong_tool=bool(wrong), accepted=bool(pick))
        out[method] = row
        if not pick:
            continue
        r = pick.chosen
        row.update(
            index=r.index,
            pixel=r.pixel,
            visible=truth[r.index].hit(r.pixel),
            score=pick.score,
            shifted=r != pick.anchor,
        )
        if not physics:
            continue
        if r not in sim:
            sim[r] = simulate(seed, style, truth[0], pick)
        row["simulation"] = sim[r]
    return dict(seed=seed, style=style, negative=negative, cover=cover, **out)


def report(rows, physics):
    summary = {}
    indicators = {}
    for method in ("baseline", "guard"):
        attempts = [r[method] for r in rows if r[method]["accepted"]]
        stats = dict(
            accepted=len(attempts),
            abstentions=len(rows) - len(attempts),
            wrong_tool=sum(r[method]["wrong_tool"] for r in rows),
            off_strip=sum(not x["visible"] for x in attempts),
        )
        if physics:
            complete = [x for x in attempts if x["simulation"]["outcome"] == "verified"]
            good = [x["simulation"] for x in complete if x["visible"]]
            stats.update(
                complete=len(complete),
                valid=len(good),
                off_strip_completed=len(complete) - len(good),
                holds=Counter(
                    x["simulation"]["reason"]
                    for x in attempts
                    if x["simulation"]["reason"]
                ),
                unintended_contact=sum(
                    bool(x["simulation"].get("unintended_contact")) for x in attempts
                ),
                p95_place_m=float(np.percentile([s["final_error_m"] for s in good], 95))
                if good
                else None,
                p95_roll_nm=float(np.percentile([s["peak_roll_nm"] for s in good], 95))
                if good
                else None,
            )
        indicators[method] = np.array(
            [
                int(
                    r[method]["accepted"]
                    and r[method]["visible"]
                    and (
                        not physics or r[method]["simulation"]["outcome"] == "verified"
                    )
                )
                for r in rows
            ]
        )
        summary[method] = stats
    delta = indicators["guard"] - indicators["baseline"]
    rng = np.random.default_rng(820934)
    means = []
    for style in DISTORTIONS:
        subset = delta[[r["style"] == style for r in rows]]
        if len(subset):
            means.append(rng.choice(subset, (4000, len(subset))).mean(1))
    return dict(
        pairs=len(rows),
        results=summary,
        gains=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        mean_gain=float(np.mean(delta)),
        interval_95=np.percentile(np.mean(means, axis=0), [2.5, 97.5]).tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("guard", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=9185300)
    p.add_argument("--per-style", type=int, default=90)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--cover", action="store_true")
    p.add_argument("--physics", action="store_true")
    args = p.parse_args()
    if args.seed < 0 or not 1 <= args.workers <= 12 or not 1 <= args.per_style <= 1000:
        p.error("invalid sweep settings")
    rng = np.random.default_rng(args.seed)
    jobs = []
    for j, style in enumerate(DISTORTIONS):
        labels = KNOWN + UNSEEN
        order = rng.permutation(labels * math.ceil(args.per_style / len(labels)))
        jobs.extend(
            [
                (
                    args.seed + 10000 * j + k,
                    style,
                    str(order[k]),
                    args.cover,
                    args.physics,
                )
                for k in range(args.per_style)
            ]
        )
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=init, initargs=(args.models, args.guard)
    ) as pool:
        rows = list(pool.map(episode, jobs, chunksize=2))
    summary = dict(
        scope="synthetic-guard",
        seed=args.seed,
        cover=args.cover,
        contact=args.physics,
        inspector_sha256=digest((args.models / "models.json").read_bytes()),
        guard_sha256=digest((args.guard / "surface.json").read_bytes()),
        **report(rows, args.physics),
    )
    seal(args.output, canonical(dict(**summary, rows=rows)) + b"\n")
    print(canonical(summary).decode())


if __name__ == "__main__":
    main()
