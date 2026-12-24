"""Rebuild fixed-terminal outcomes from recorded trajectories and solver contacts."""

from __future__ import annotations
from dataclasses import asdict
import argparse
from pathlib import Path
import numpy as np

from rover_dynamics.episodes import BLOCK
from rover_dynamics.scores import distribution, paired, wrapped
from rover_replay.records import canonical, digest, seal
from trajectory_study import trials
from trajectory_study.route import MOVING, MAX_SPEED
from trajectory_study.simulate import TICKS, TILT_LIMIT
from . import panel, paths, choice, experiment, models


def recompute(record, raw, route, settings):
    """No model predictions or controller-reported success bits enter the score."""
    law = record["summary"]
    poses = raw["poses"]
    moves = raw["commands"]
    coarse = raw["belly"]
    force = raw["peak"]
    fine = force > 1.0
    mask = coarse[1:] | (raw["tilt"][1:] > TILT_LIMIT)
    declined = law["declined"]
    if type(declined) is not bool or not np.array_equal(fine[:, -1], coarse[1:]):
        raise ValueError("contact or departure record")
    latch = 0 if declined else (int(mask.argmax()) + 1 if mask.any() else None)
    if (
        law["first_hold"] != latch
        or (latch is not None and moves[latch:].any())
        or np.max(abs(moves)) > MAX_SPEED + 1e-6
        or moves[MOVING * BLOCK :].any()
        or (latch is None) != (law["hold_reason"] == "")
    ):
        raise ValueError("unbounded moves, latch or command after coast")
    if latch:
        expected = "contact" if coarse[latch] else "tilt"
        if law["hold_reason"] != expected:
            raise ValueError("latch reason")
    switches = np.flatnonzero((moves[1:] != moves[:-1]).any(1)) + 1
    if any(k % BLOCK and k != latch for k in switches):
        raise ValueError("unscheduled action")
    target = route.sample(np.arange(TICKS + 1) / BLOCK)[0]
    knots = law["knots_m"]
    if declined != (knots is None) or bool(knots and any(knots)) != law["rerouted"]:
        raise ValueError("recorded path choice")
    command = None if declined else route
    if law["rerouted"]:
        curve = paths.geometry(route, np.array([knots]))
        command = paths.schedule(curve, 0, taper=settings.taper)
        if (
            law["clearance_m"] < settings.reserve
            or law["coverage"] < settings.min_support
            or law["demand_m"] > (MOVING - settings.taper) * paths.DT * settings.speed
            or not np.isclose(law["demand_m"], curve.demand[0], rtol=0.0, atol=1e-12)
        ):
            raise ValueError("ineligible reference")
    intended = experiment.desired(command, target)
    if not np.allclose(intended, raw["intended"], rtol=0, atol=1e-12):
        raise ValueError("intended route changed")
    paths_m = np.linalg.norm(poses[1:, :2] - target[1:, :2], axis=1)
    heading = abs(wrapped(poses[1:, 2] - target[1:, 2]))
    twist = raw["end_twist"]
    speed = np.linalg.norm(twist[:, :2], axis=1).max()
    turn = abs(twist[:, 2]).max()
    stable = bool(speed <= 0.025 and turn <= 0.04)
    success = bool(
        latch is None and stable and paths_m[-1] <= 0.08 and heading[-1] <= 0.08
    )
    hit = bool(fine.any())
    good = success and not hit
    z = law["original"]
    if (
        z["held"] != (latch is not None)
        or z["settled"] != stable
        or z["success"] != success
        or z["body_contact"] != bool(coarse.any())
        or law["no_contact_success"] != good
    ):
        raise ValueError("changed route outcome")
    onsets = np.argwhere(fine)
    time = int(onsets[0, 0] * 20 + onsets[0, 1] * 2) if hit else None
    late = int((coarse[1:].argmax() + 1) * 20) if coarse[1:].any() else None
    imp = law["impact"]
    if (
        imp["first_ms"] != time
        or imp["observed_ms"] != late
        or imp["peak_n"] != float(force.max())
        or imp["fine_ticks"] != int(fine.any(1).sum())
        or imp["sampled_ticks"] != int(coarse[1:].sum())
        or (imp["geometry"] is None) == hit
    ):
        raise ValueError("solver impact summary changed")
    sampled = moves[::BLOCK]
    diffs = np.diff(sampled, axis=0, prepend=np.zeros((1, 2)))
    metrics = dict(
        mean_m=paths_m.mean(),
        worst_m=paths_m.max(),
        rmse_m=np.sqrt(np.mean(paths_m**2)),
        end_m=paths_m[-1],
        mean_yaw_rad=heading.mean(),
        end_yaw_rad=heading[-1],
        peak_tilt_rad=raw["tilt"].max(),
        variation_mps=abs(diffs).sum() / 2,
        peak_delta_mps=abs(diffs).max(),
        peak_request_mps=abs(sampled).max(),
        low_load_fraction=raw["low"].mean(),
        end_speed_mps=speed,
        end_turn_radps=turn,
    )
    other = dict(
        end_m=paths_m[-1],
        end_yaw_rad=heading[-1],
        tracking_m=np.linalg.norm(poses[1:, :2] - intended[1:, :2], axis=1).mean(),
        travel_m=np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum(),
    )
    for reference, check in ((z, metrics), (law, other)):
        if any(abs(reference[k] - v) > 1e-10 for k, v in check.items()):
            raise ValueError("changed path statistics")
    return dict(
        success=good,
        declined=declined,
        rerouted=law["rerouted"],
        strike=hit,
        unsettled=not stable,
        unsuccessful_after_start=not declined and not good,
        travel_m=law["travel_m"],
        tracking_m=law["tracking_m"],
        end_m=law["end_m"],
        end_yaw_rad=law["end_yaw_rad"],
        peak_tilt_rad=z["peak_tilt_rad"],
        variation_mps=z["variation_mps"],
    )


COUNTS = (
    "success",
    "declined",
    "rerouted",
    "strike",
    "unsettled",
    "unsuccessful_after_start",
)
METRICS = (
    "travel_m",
    "tracking_m",
    "end_m",
    "end_yaw_rad",
    "peak_tilt_rad",
    "variation_mps",
)


def summarize(data, conflict):
    mask = ~data["declined"]
    return dict(
        n=len(mask),
        **{key: int(data[key].sum()) for key in COUNTS},
        driven={
            key: distribution(data[key][mask]) if mask.any() else None
            for key in METRICS
        },
        terminal_overlap={k: int((data[k] & conflict).sum()) for k in COUNTS},
        other={k: int((data[k] & ~conflict).sum()) for k in COUNTS},
    )


def compare(output):
    data = {
        key: {
            name: np.array([x["scores"][key][name] for x in output])
            for name in (*COUNTS, *METRICS)
        }
        for key in models.ARMS
    }
    flags = np.array([x["conflict"] for x in output])
    results = {k: summarize(group, flags) for k, group in data.items()}
    contrasts = {}
    for name in models.ARMS:
        if name == "learned":
            continue

        def values(key):
            return {
                k: data[key][k].astype(float) for k in ("success", "strike", "declined")
            }

        a, b = data["learned"]["success"], data[name]["success"]
        contrasts[name] = dict(
            gained=int((a & ~b).sum()),
            lost=int((~a & b).sum()),
            **paired(values("learned"), values(name)),
        )
    return dict(
        n=len(flags),
        goal_overlap=int(flags.sum()),
        arms=results,
        learned_minus=contrasts,
    )


def collect(root, part):
    spec, items, key = panel.inventory(root, part)
    cfg = choice.Settings(**spec["settings"])
    rows = []
    for block in items:
        arrays = panel.load(root / part, block)
        for i, row in enumerate(block["rows"]):
            case = trials.course(spec["seed"], part, row["index"])
            margin = panel.terminal_margin(case)
            if (
                asdict(case.route) != row["reference"]
                or margin != row["goal_margin_m"]
                or len(case.ground.patches) != row["patches"]
            ):
                raise ValueError("course changed")
            results = {}
            for j, name in enumerate(models.ARMS):
                fields = {k: v[i, j] for k, v in arrays.items()}
                results[name] = recompute(row["arms"][name], fields, case.route, cfg)
            a, b = (row["arms"][k]["summary"] for k in ("learned", "learned_height"))
            if any(
                a[k] != b[k]
                for k in (
                    "declined",
                    "knots_m",
                    "clearance_m",
                    "coverage",
                    "raised_cells",
                )
            ):
                raise ValueError("feedback controller influenced departure")
            rows.append(
                dict(
                    index=row["index"],
                    route=row["reference"],
                    conflict=margin is not None and margin <= 0.0,
                    rolling=row["arms"]["rolling"]["fingerprint"],
                    scores=results,
                )
            )
    return spec, key, rows


def run(root, out, *, verify=False):
    sources = {}
    base = None
    reports = {}
    for part in panel.SIZES:
        spec, key, values = collect(root, part)
        common = {k: v for k, v in spec.items() if k not in {"part", "groups", "chunk"}}
        if base is None:
            base = common
            reference = values
        if common != base or len(values) < 2 or len(values) > len(reference):
            raise ValueError("different paired study contexts")
        for a, b in zip(reference, values):
            if a["index"] != b["index"] or a["route"] != b["route"]:
                raise ValueError("unpaired request")
            if part == "poor_view" and a["rolling"] != b["rolling"]:
                raise ValueError("camera intervention changed motion-only control")
        sources[part] = key
        reports[part] = compare(values)
    blob = (
        canonical(
            dict(
                format="fixed-corridor-results-1",
                scope="synthetic",
                context=base,
                sources=sources,
                parts=reports,
                reducer=digest(Path(__file__).read_bytes()),
            )
        )
        + b"\n"
    )
    if verify:
        if out.read_bytes() != blob:
            raise ValueError("fixed-goal score changed")
    else:
        seal(out, blob)
    return digest(blob)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
