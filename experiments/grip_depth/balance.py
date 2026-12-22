"""Can a second observed point closer to the head reduce rotational slip?"""

from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import math
import numpy as np

from rover_replay.manip.pick_trial import transfer
from rover_replay.records import canonical, seal, digest
from .center import recenter
from .contact import setup, DESTINATION, locate
from .multiview import view_set, choose
from .proposal import propose
from .scene import calibration, make, DISTORTIONS, KNOWN, UNSEEN


def offset_reading(view, rig, reading, shift, *, candidate=None):
    """Reacquire a visible cross section. Never command an extrapolated point."""
    p = propose(view) if candidate is None else candidate
    if p.pixel is None or not 0.010 <= abs(shift) <= 0.032:
        return None
    point = np.array(p.point_m) + shift * np.array(p.direction)
    pix = tuple(int(round(79.5 + view.focal * x / point[2])) for x in point[:2])
    if any(not 3 <= v < 157 for v in pix):
        return None
    c = recenter(view, replace(p, pixel=pix, point_m=tuple(map(float, point))))
    if c.point_m is None:
        return None
    try:
        xyz, _ = locate(rig, c.point_m, p.direction)
    except ValueError:
        return None
    d = np.subtract(xyz[:2], reading.point[:2])
    axis = np.array([math.cos(reading.angle), math.sin(reading.angle)])
    along = axis @ d
    across = axis[0] * d[1] - axis[1] * d[0]
    if not 0.010 <= math.copysign(1.0, shift) * along <= 0.034 or abs(across) > 0.004:
        return None
    return replace(reading, pixel=c.pixel, point=xyz)


def job(settings):
    seed, style, negative, rule, shift = settings
    readings, truth = view_set(seed, "pick", style)
    missed = choose(view_set(seed, negative, style)[0], rule)
    base = choose(readings, rule)
    primary = dict(
        seed=seed,
        style=style,
        negative=negative,
        wrong_tool=missed is not None,
        eligible=base is not None,
        alternative=False,
    )
    if base is None:
        return primary
    chosen = offset_reading(
        make(seed, "pick", style, base.index)[0],
        calibration(seed, style, base.index),
        base,
        shift,
    )
    primary["alternative"] = chosen is not None
    # No hidden geometry was passed into either candidate choice.
    source, axis = locate(calibration(seed, style), truth[0].center, truth[0].axis)
    rng = np.random.default_rng(1763 + seed)
    kg, mu = float(rng.uniform(0.145, 0.222)), float(rng.uniform(0.58, 1.0))
    for method, r in (("center", base), ("balance", chosen)):
        if r is None:
            primary[method] = primary["center"]
            continue
        off = tuple(a - b for a, b in zip(r.point[:2], base.point[:2]))
        try:
            result = transfer(
                seed,
                source,
                axis,
                truth[0].width_m,
                kg,
                mu,
                r.point,
                math.remainder(r.angle, math.pi),
                DESTINATION,
                speed=True,
                stabilize=True,
                stand=0.108,
                placement_offset=off,
            )
        except ValueError as e:
            if str(e) not in ("outside_fixture", "bench_bounds", "blocked_fixture"):
                raise
            result = dict(outcome="abstained", reason=str(e))
        result["on_strip"] = truth[r.index].hit(r.pixel)
        primary[method] = result
    return primary


def compare(rows):
    report = {}
    vectors = []
    for name in ("center", "balance"):
        attempts = [r[name] for r in rows if r["eligible"]]
        flags = np.array(
            [int(r["eligible"] and r[name]["outcome"] == "verified") for r in rows]
        )
        vectors.append(flags)
        good = [a for a in attempts if a["outcome"] == "verified"]
        report[name] = dict(
            verified=len(good),
            reasons=Counter(a["reason"] for a in attempts if a["reason"]),
            unintended=sum(bool(a.get("unintended_contact")) for a in attempts),
            off_strip=sum(not a["on_strip"] for a in attempts),
            off_strip_completed=sum(not a["on_strip"] for a in good),
            p95_place_m=float(np.percentile([a["final_error_m"] for a in good], 95))
            if good
            else None,
            p95_roll_nm=float(np.percentile([a["peak_roll_nm"] for a in good], 95))
            if good
            else None,
        )
    diff = vectors[1] - vectors[0]
    return dict(
        pairs=len(rows),
        accepted=sum(r["eligible"] for r in rows),
        wrong_tool=sum(r["wrong_tool"] for r in rows),
        shifted=sum(r["alternative"] for r in rows),
        results=report,
        gains=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=301984)
    p.add_argument("--per-style", type=int, default=18)
    p.add_argument("--shift", type=float, default=0.024)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--rule", choices=("first", "revisit", "best", "two"), default="revisit"
    )
    args = p.parse_args()
    if (
        args.seed < 0
        or not 1 <= args.workers <= 12
        or not 1 <= args.per_style <= 1000
        or not 0.01 <= args.shift <= 0.032
    ):
        p.error("invalid sweep settings")
    rng = np.random.default_rng(args.seed)
    jobs = []
    for j, style in enumerate(DISTORTIONS):
        labels = KNOWN + UNSEEN
        order = rng.permutation(labels * math.ceil(args.per_style / len(labels)))
        jobs.extend(
            [
                (args.seed + 10000 * j + k, style, str(order[k]), args.rule, args.shift)
                for k in range(args.per_style)
            ]
        )
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=setup, initargs=(args.models,)
    ) as pool:
        rows = list(pool.map(job, jobs))
    summary = dict(
        scope="synthetic-offset",
        seed=args.seed,
        shift=args.shift,
        rule=args.rule,
        inspector_sha256=digest((args.models / "models.json").read_bytes()),
        **compare(rows),
    )
    seal(args.output, canonical(dict(**summary, rows=rows)) + b"\n")
    print(canonical(summary).decode())


if __name__ == "__main__":
    main()
