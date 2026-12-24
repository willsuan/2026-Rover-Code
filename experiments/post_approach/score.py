"""Score confirmed stops from immutable sensors, force samples and joint states."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import argparse
import math
import cv2
import numpy as np

from corridor_study import paths, experiment
from rover_dynamics.episodes import BLOCK
from rover_dynamics.scores import distribution, paired
from rover_replay.records import digest, canonical, seal
from trajectory_study.simulate import TICKS, TILT_LIMIT
from . import archive, mission, physical, region, target, arrival

FLAGS = (
    "success",
    "indicated",
    "incorrect",
    "range_error",
    "wrong_axis",
    "strike",
    "stable",
    "physical",
    "too_near",
    "too_far",
    "declined",
    "held",
    "rotated",
    "detour",
    "missed_physical",
    "incorrect_after_strike",
)


def validate_route(c, scene, start, arm, result, raw, cfg):
    label = result["summary"]
    initial = c.route.sample(np.arange(TICKS + 1) / BLOCK)[0]
    blocked = label["declined"]
    if type(blocked) is not bool or blocked != (label["knots_m"] is None):
        raise ValueError("departure flag")
    if blocked:
        if result["terminal"] is not None or raw["intended"].any():
            raise ValueError("declined with path")
        return False, False
    plan = start.plan(arm, scene.request)
    if plan is None:
        if result["terminal"] is not None:
            raise ValueError("modified fixed endpoint")
        yaw, radius = 0.0, region.STANDOFF
        goal = scene.request.map_xy
    else:
        if plan.xy is None:
            raise ValueError("missing required survey")
        yaw, radius = result["terminal"]
        if (
            (not plan.flexible and (yaw != 0 or radius != plan.aim))
            or abs(yaw) > 0.75
            or abs(radius - plan.aim) > 0.036
        ):
            raise ValueError("terminal selection outside permitted region")
        goal = plan.xy
    knots = label["knots_m"]
    if (
        len(knots) != 3
        or label["eligible"] < 1
        or label["eligible"] > label["candidates"]
    ):
        raise ValueError("planner summary")
    anchor = target.Guide(goal[0] - region.STANDOFF, goal[1], c.route.bow)
    curve = region.curves(anchor, np.asarray([[yaw, radius, *knots]]))
    if (
        label["coverage"] < cfg.min_support
        or label["clearance_m"] < cfg.reserve
        or label["demand_m"] > (paths.MOVING - cfg.taper) * paths.DT * cfg.speed
        or abs(curve.demand[0] - label["demand_m"]) > 1e-10
    ):
        raise ValueError("infeasible path")
    schedule = paths.schedule(curve, 0, taper=cfg.taper)
    options = [experiment.desired(schedule, initial)]
    # An unchanged axial route keeps the original sinusoidal clock.
    x = goal[0] - radius
    if not any(knots) and not yaw and 2.4 <= x <= 3.3 and abs(goal[1]) <= 0.5:
        command = paths.Route(x, goal[1], c.route.bow)
        if arm == "fixed":
            options.append(initial)
        elif radius == plan.aim:
            t = command.sample(np.arange(paths.MOVING + 1))[0]
            v = command.sample(np.arange(paths.MOVING) + 0.5)[1]
            options.append(experiment.desired(paths.Scheduled(t, v), initial))
    if not any(np.allclose(a, raw["intended"], rtol=0, atol=1e-11) for a in options):
        raise ValueError("trajectory differs from selected route")
    return bool(yaw), bool(any(knots))


def validate_drive(summary, raw):
    moves = raw["commands"]
    coarse = raw["belly"]
    force = raw["peak"]
    hits = force > 1.0
    alert = coarse[1:] | (raw["tilt"][1:] > TILT_LIMIT)
    latch = (
        0 if summary["declined"] else (int(alert.argmax()) + 1 if alert.any() else None)
    )
    if (
        latch != summary["first_hold"]
        or (latch is not None and moves[latch:].any())
        or bool(summary["hold_reason"]) != (latch is not None)
        or (
            latch and summary["hold_reason"] != ("contact" if coarse[latch] else "tilt")
        )
    ):
        raise ValueError("incorrect hold")
    if any(
        j % BLOCK and j != latch
        for j in 1 + np.flatnonzero((moves[1:] != moves[:-1]).any(axis=1))
    ):
        raise ValueError("off-clock demand")
    first = None
    if hits.any():
        step, sample = np.argwhere(hits)[0]
        first = int(step * 20 + sample * 2)
    if summary["impact"]["first_ms"] != first or summary["impact"]["peak_n"] != float(
        force.max()
    ):
        raise ValueError("solver force summary")
    return latch is not None


def reader(outcome, check, scene, raw, gap, declined, held, rotated, detour):
    if check["reason"] == "" and (
        held
        or check["seen"] != 3
        or check["expires_ms"] <= scene.request.stop_ms + mission.DELAY
        or check["xy"] is None
        or math.dist(scene.request.map_xy, check["xy"]) > 0.36
    ):
        raise ValueError("unqualified arrival")
    actual = mission.assess(check, gap, scene, raw, held)
    if canonical(outcome) != canonical(actual):
        raise ValueError("terminal score")
    return dict(
        **actual,
        declined=declined,
        held=held,
        rotated=rotated,
        detour=detour,
        missed_physical=actual["physical"] and not actual["success"],
        incorrect_after_strike=actual["incorrect"] and actual["strike"],
        reason=check["reason"] or "indicated",
        final_m=gap["final"]["hi_m"],
        minimum_m=gap["minimum"]["lo_m"],
    )


def checked(row, arrays, recipe):
    c, scene = mission.conditions(recipe["seed"], recipe["part"], row["index"])
    if (
        set(row["arms"]) != set(mission.ARMS)
        or canonical(asdict(scene)) != canonical(row["scene"])
        or asdict(c.route) != row["reference"]
    ):
        raise ValueError("wrong course or post")
    saved = row["survey"]
    ref = saved["request"]
    req = arrival.Request(**{**ref, "map_xy": tuple(ref["map_xy"])})
    h = saved["hint"]
    hint = arrival.Hint(
        req,
        h["ready_ms"],
        h["expires_ms"],
        tuple(h["xy"]) if h["xy"] else None,
        h["reason"],
    )
    start = mission.Start(req, hint, tuple(saved["receipts"]))
    if canonical(asdict(start)) != canonical(saved) or len(set(start.receipts)) != 3:
        raise ValueError("changed survey")
    cfg = archive.Settings(**recipe["settings"])
    arms = {}
    controls = {}
    for j, arm in enumerate(mission.ARMS):
        result = row["arms"][arm]
        raw = {k: v[j] for k, v in arrays.items()}
        label = result["summary"]
        rotated, detour = validate_route(c, scene, start, arm, result, raw, cfg)
        held = validate_drive(label, raw)
        gap = asdict(physical.measure(c.ground, raw["qpos"], mission.station(scene)))
        if canonical(gap) != canonical(result["gap"]):
            raise ValueError("post distance changed")
        names = {"wide", *mission.AUX} if arm in mission.INSPECT else {"wide"}
        devices = {"wide", "narrow"} if arm in mission.INSPECT else {"wide"}
        if (
            names != set(result["checks"])
            or names != set(result["outcome"])
            or devices != set(result["shots"])
            or any(len(set(v)) != 3 for v in result["shots"].values())
        ):
            raise ValueError("incomplete terminal observation")
        for key, check in result["checks"].items():
            if (
                not check["reason"]
                and key != "legacy"
                and (
                    check["near_m"] < arrival.TOO_NEAR
                    or check["far_m"] > arrival.TOO_FAR
                )
            ):
                raise ValueError("invalid bound")
            values = reader(
                result["outcome"][key],
                check,
                scene,
                raw,
                gap,
                label["declined"],
                held,
                rotated,
                detour,
            )
            values["hold_reason"] = label["hold_reason"]
            if key == "wide":
                arms[arm] = values
            else:
                controls[arm + "_" + key] = values
    return dict(
        arms=arms,
        controls=controls,
        survey=hint.reason or "measured",
        survey_error_m=math.dist(hint.xy, mission.station(scene)) if hint.xy else None,
        nominal_error_m=math.dist(scene.request.map_xy, mission.station(scene)),
    )


def describe(values):
    x = np.array([v for v in values if v is not None])
    return distribution(x) if x.size else None


def summarize(data):
    counts = {k: sum(int(r[k]) for r in data) for k in FLAGS}
    return dict(
        n=len(data),
        **counts,
        refusals=dict(Counter(r["reason"] for r in data if not r["held"])),
        holds=dict(Counter(r["hold_reason"] for r in data if r["held"])),
        axis_m=describe(r["error_m"] for r in data),
        final_when_moving_m=describe(r["final_m"] for r in data if not r["declined"]),
        minimum_when_moving_m=describe(
            r["minimum_m"] for r in data if not r["declined"]
        ),
    )


def differences(a, b):
    def flags(rows):
        return {
            k: np.array([r[k] for r in rows])
            for k in ("success", "incorrect", "strike")
        }

    z, w = flags(a), flags(b)
    return dict(
        gained=int((z["success"] & ~w["success"]).sum()),
        lost=int((w["success"] & ~z["success"]).sum()),
        **paired(z, w),
    )


def compare(rows):
    main = {k: [r["arms"][k] for r in rows] for k in mission.ARMS}
    extra = {k: [r["controls"][k] for r in rows] for k in rows[0]["controls"]}
    return dict(
        n=len(rows),
        arms={k: summarize(a) for k, a in main.items()},
        controls={k: summarize(a) for k, a in extra.items()},
        survey=dict(Counter(r["survey"] for r in rows)),
        nominal_m=describe(r["nominal_error_m"] for r in rows),
        survey_m=describe(r["survey_error_m"] for r in rows),
        region_minus={
            k: differences(main["region"], a) for k, a in main.items() if k != "region"
        },
        wide_minus={k: differences(main[k.split("_")[0]], a) for k, a in extra.items()},
    )


def run(root, out, *, verify=False, progress=None):
    base = None
    sources = {}
    parts = {}
    for part in archive.SIZES:
        store = archive.stored(root, part)
        recipe = store.recipe
        common = {
            k: v for k, v in recipe.items() if k not in ("part", "groups", "chunk")
        }
        if base is None:
            base = common
        if base != common or recipe["groups"] < 2:
            raise ValueError("unmatched trial contexts")
        sources[part] = store.inventory()[1]
        values = []
        for row, arrays in store.read():
            values.append(checked(row, arrays, recipe))
            if progress and len(values) % 32 == 0:
                progress(f"{part} {len(values)}/{recipe['groups']}")
        parts[part] = compare(values)
    raw = (
        canonical(
            dict(
                format="post-results-1",
                scope="synthetic",
                context=base,
                sources=sources,
                parts=parts,
                reducer=digest(Path(__file__).read_bytes()),
            )
        )
        + b"\n"
    )
    if verify:
        if out.read_bytes() != raw:
            raise ValueError("post scores changed")
    else:
        seal(out, raw)
    return digest(raw)


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
