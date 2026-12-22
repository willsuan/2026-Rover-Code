"""Paired camera-to-ground experiment. No true poses or depths enter the observer."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
import time
import math
import cv2 as cv
import numpy as np

from rover_replay.camera import RGBD
from rover_replay.clock import Stamp
from rover_replay.geometry import Footprint
from rover_replay.ground import GroundView
from rover_replay.ground_trial import CASES, scenario
from rover_replay.records import Profile, canonical, digest, seal
from .field import LIGHT, Housing, rig, render, deck_mask
from .mounts import candidate
from .policy import POLICIES, network, predict, probability, features

CLEAR = ("flat", "ramp", "cross", "outside")
STEPS = ("rise", "curb", "drop", "trench")
NEGATIVE = ("blank", "excess")
TARGET = 1.40
BODY = Footprint()


def placements():
    return dict(low=rig(), high=candidate("nominal", (0.35, 1.15, 52.5)))


def compare(images, mount, occlusion, mode, model, profile, worker=None, compact=None):
    # One matching result, two selection policies. The classifier may only
    # remove support. Either observer must independently fit its reference.
    start = time.perf_counter_ns()
    out = predict(
        images, mode, worker=worker, strips=mode == "block" and worker is not None
    )
    z = images.camera.axial(out.disparity)
    ok = out.valid & (out.error <= 1.0) & np.isfinite(z) & ~occlusion
    z[~ok] = np.nan
    matched = time.perf_counter_ns()
    net, meta = model
    cut = meta["thresholds"][mode]
    p = (
        probability(net, features(images, out))
        if compact is None
        else compact.score(net, images, out, ok, cut)
    )
    filtered = np.where(ok & (p >= cut), z, np.nan)
    scored = time.perf_counter_ns()
    result = dict(match_ns=matched - start, confidence_ns=scored - matched)
    measurements = {}
    for name, depth in [("reciprocal", z), ("filtered", filtered)]:
        frame = RGBD(
            Stamp(1, 1000, 1),
            Stamp(1, 1000, 1),
            1,
            mount.calibration,
            mount.camera,
            images.left,
            depth,
        )
        observer = GroundView(mount, 1, profile)
        tic = time.perf_counter_ns()
        patch = observer.consume(1045, frame)
        ns = time.perf_counter_ns() - tic
        gap = patch.forward(BODY)
        result[name] = dict(
            forward=gap,
            reason=patch.reason,
            plane=patch.plane,
            grid_sha256=digest(patch.cells),
            accepted=int(np.isfinite(depth).sum()),
            ground_ns=ns,
        )
        measurements[name] = (patch, depth)
    # Fitting again after trimming outliers can increase clearance, even
    # though no new points exist. Never promote either image policy alone.
    nearest = min(result[k]["forward"] for k in ("reciprocal", "filtered"))
    missing = result["reciprocal"]["reason"] or result["filtered"]["reason"]
    result["intersection"] = dict(forward=nearest, reason=missing)
    # Sensitivity to the matcher footprint. Subtract the angular radius of
    # a support window on a level surface. This is an additional veto, not
    # an error bound on unknown terrain or long-range SGBM propagation.
    radius = 7 if mode == "block" else 2
    x = nearest + BODY.front - mount.pose.x
    angle = math.atan2(mount.height_m, x) + math.atan(radius / mount.camera.fy)
    reduced = max(0.0, mount.height_m / math.tan(angle) + mount.pose.x - BODY.front)
    result["window"] = dict(forward=min(reduced, nearest), reason=missing)
    return result, measurements


def summarize(rows):
    result = {}
    for layout in sorted({r["layout"] for r in rows}):
        for mode in sorted({r["mode"] for r in rows}):
            for light in (*LIGHT, "all"):
                a = [
                    r
                    for r in rows
                    if r["layout"] == layout
                    and r["mode"] == mode
                    and (light == "all" or r["lighting"] == light)
                ]
                if not a:
                    continue

                def group(cases):
                    group = [r for r in a if r["case"] in cases]

                    def passed(r, n):
                        return r[n]["forward"] >= TARGET

                    def over(r, n):
                        return (
                            r["edge_m"] is not None
                            and r[n]["forward"] > r["edge_m"] + 1e-6
                        )

                    data = dict(n=len(group))
                    for key in ("reciprocal", "filtered", "intersection", "window"):
                        data[key] = dict(
                            supported=sum(passed(r, key) for r in group),
                            beyond_edge=sum(over(r, key) for r in group),
                            missing_reference=sum(
                                bool(r[key]["reason"]) for r in group
                            ),
                        )
                    data["new_support"] = sum(
                        passed(r, "filtered") and not passed(r, "reciprocal")
                        for r in group
                    )
                    data["lost_support"] = sum(
                        passed(r, "reciprocal") and not passed(r, "filtered")
                        for r in group
                    )
                    data["new_overrun"] = sum(
                        over(r, "filtered") and not over(r, "reciprocal") for r in group
                    )
                    data["removed_overrun"] = sum(
                        over(r, "reciprocal") and not over(r, "filtered") for r in group
                    )
                    return data

                timings = [
                    (r["match_ns"] + r["confidence_ns"] + r["filtered"]["ground_ns"])
                    * 1e-6
                    for r in a
                ]
                result[f"{layout}/{mode}/{light}"] = dict(
                    clear=group(CLEAR),
                    physical=group(STEPS),
                    missing=group(("gap",)),
                    unqualified=group(NEGATIVE),
                    filtered_ms=np.percentile(timings, [50, 95, 99, 100]).tolist(),
                )
    return result


def run(seed, n, folder, *, modes, layouts, styles, accelerate=False):
    if not 1 <= n <= 1000 or seed < 0:
        raise ValueError("trial_range")
    cv.setNumThreads(1)
    profile = Profile.read()
    mounts = placements()
    model = network(folder)
    native = None
    if accelerate:
        from .compact import Compact

        native = Compact(model[0])
    rows = []
    examples = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for j in range(n):
            for case in CASES:
                desc = scenario(seed + j, case)
                obstacle = desc.feature if case in STEPS else desc.gap
                edge = obstacle.start - BODY.front if obstacle else None
                for title in layouts:
                    mount = mounts[title]
                    mask = deck_mask(mount)
                    for style in styles:
                        images = render(mount, desc, style)
                        for mode in modes:
                            pair, detail = compare(
                                images,
                                mount,
                                mask,
                                mode,
                                model,
                                profile,
                                pool if accelerate else None,
                                native,
                            )
                            rows.append(
                                dict(
                                    seed=seed + j,
                                    case=case,
                                    layout=title,
                                    lighting=style,
                                    mode=mode,
                                    edge_m=edge,
                                    scene=asdict(desc),
                                    **pair,
                                )
                            )
                            if (
                                j == 0
                                and mode == "block"
                                and title == "high"
                                and style == "granular"
                            ):
                                examples.append(
                                    dict(
                                        case=case,
                                        **{
                                            k: v[0].grid.tolist()
                                            for k, v in detail.items()
                                        },
                                    )
                                )
            print(seed + j, len(rows), flush=True)
    return dict(
        scope="simulated-deck-and-stereo",
        seed=seed,
        count=n,
        model=model[1]["model"],
        opencv=cv.__version__,
        numpy=np.__version__,
        accelerated=accelerate,
        layouts={k: asdict(mounts[k]) for k in layouts},
        styles=styles,
        geometry=asdict(Housing()),
        target_m=TARGET,
        modes=modes,
        examples=examples,
        summary=summarize(rows),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=24437)
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--accelerate", action="store_true")
    p.add_argument("--mode", choices=POLICIES, nargs="+", default=list(POLICIES))
    p.add_argument(
        "--mount", choices=placements(), nargs="+", default=list(placements())
    )
    p.add_argument("--styles", choices=LIGHT, nargs="+", default=list(LIGHT))
    a = p.parse_args()
    data = run(
        a.seed,
        a.count,
        a.model,
        modes=a.mode,
        layouts=a.mount,
        styles=a.styles,
        accelerate=a.accelerate,
    )
    seal(a.output, canonical(data) + b"\n")
    for k, v in data["summary"].items():
        if k.endswith("all"):
            print(k, v)
