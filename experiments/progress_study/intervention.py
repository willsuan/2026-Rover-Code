"""Branch at the first causal warning, preserve delay queues and replay a zero request."""

from __future__ import annotations

from pathlib import Path
import argparse

import numpy as np
from contact_study.instrumented import Inspector
from contact_study.replay import THRESHOLD_N
from rover_dynamics.episodes import HISTORY
from rover_dynamics.run import PERIOD_MS, Motor, Trace
from rover_replay.records import digest, canonical, parse, seal, natural
from trajectory_study.simulate import TICKS, TILT_LIMIT
from . import recordings, flights, evaluate, evidence

DELAYS = (0, 200)


def replay(course, raw, cut):
    cut = natural(cut, 0, TICKS)
    if raw["commands"].shape != (TICKS, 2):
        raise ValueError("recorded requests")
    rig = Inspector(course.ground, Motor(**course.motor))
    states = [rig.prefix(HISTORY)]
    commands = raw["commands"].copy()
    commands[cut:] = 0.0
    for left, right in commands:
        states.append(rig.tick(left, right))
    trace = Trace.stack(commands, states)
    impact = rig.contacts()
    if not all(
        np.array_equal(a[:n], raw[key][:n])
        for a, key, n in (
            (trace.pose, "poses", cut + 1),
            (trace.tilt, "tilt", cut + 1),
            (trace.belly, "belly", cut + 1),
            (impact.peak, "peak", cut),
            (trace.commands, "commands", cut),
        )
    ):
        raise ValueError("branch prefix diverged")
    return trace, impact


def travel(poses):
    return float(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum())


def limit(commands):
    return int((np.max(np.abs(commands), axis=1) >= 0.95 - 1e-6).sum()) * PERIOD_MS


def measure(raw, trace, impact, at, cut):
    if not (0 <= at <= cut <= TICKS) or trace.commands[cut:].any():
        raise ValueError("intervention timing")
    peak = impact.peak
    first = int(impact.times[impact.fine].min()) if impact.fine.any() else None
    speed = np.linalg.norm(trace.twist[-10:, :2], axis=1)
    unsettled = bool(speed.max() > 0.025 or np.abs(trace.twist[-10:, 2]).max() > 0.04)
    return dict(
        stop_ms=cut * PERIOD_MS,
        original_limit_ms=limit(raw["commands"][at:]),
        limit_ms=limit(trace.commands[at:]),
        original_travel_m=travel(raw["poses"][at:]),
        travel_m=travel(trace.pose[at:]),
        from_zero_m=travel(trace.pose[cut:]),
        end_m=float(np.linalg.norm(trace.pose[-1, :2] - raw["intended"][-1, :2])),
        unsettled=unsettled,
        excessive_tilt=bool((trace.tilt > TILT_LIMIT).any()),
        peak_n=float(peak.max()),
        first_ms=first,
        trajectory=digest(trace.qpos.tobytes() + peak.tobytes()),
    )


def forecasts(tape, rules, models):
    scores = evaluate.decisions(tape, rules, models)
    # The two arms are fixed before any outcomes are reviewed.
    return {k: scores[k] for k in evaluate.MAIN}


def rows(root, part, tape, rules, models, progress):
    archive = flights.source(root, part)
    alarms = forecasts(tape, rules, models)
    types = evaluate.categories(tape.labels)
    rec = []
    checked = 0
    for row, arrays in archive.read():
        i = row["index"]
        c = flights.course(flights.SEED, part, i)
        cache = {}
        source = recordings.samples(archive.recipe, row, arrays)
        for j, k in enumerate(flights.ARMS):
            idx = i * len(flights.ARMS) + j
            r = source[j]
            if not all(
                np.array_equal(r[key], col[idx])
                for key, col in {**vars(tape.inputs), **tape.labels}.items()
            ):
                raise ValueError("intervention observations changed")
            raw = {name: v[j] for name, v in arrays.items()}
            kind = next(name for name, use in types.items() if use[idx])
            original = int(tape.labels["first_ms"][idx])
            if bool(raw["peak"].max() > THRESHOLD_N) != (original >= 0):
                raise ValueError("original contact")
            results = {}
            for method, times in alarms.items():
                t = int(times[idx])
                if t < 0:
                    continue
                if t >= r["end_ms"] or t % evidence.INTERVAL_MS:
                    raise ValueError("invalid branch")
                results[method] = dict(alarm_ms=t, outcomes={})
                for delay in DELAYS:
                    cut = (t + delay) // PERIOD_MS
                    # Identical branches on this exact course can be shared.
                    key = (cut, raw["commands"][:cut].tobytes())
                    if key not in cache:
                        cache[key] = replay(c, raw, cut)
                        checked += 1
                    trace, impact = cache[key]
                    if not np.array_equal(
                        trace.pose[: cut + 1], raw["poses"][: cut + 1]
                    ) or not np.array_equal(impact.peak[:cut], raw["peak"][:cut]):
                        raise ValueError("mismatched fork")
                    results[method]["outcomes"][str(delay)] = measure(
                        raw, trace, impact, t // PERIOD_MS, cut
                    )
            rec.append(
                dict(
                    index=i,
                    arm=k,
                    group=kind,
                    first_ms=original,
                    original_end_m=r["end_m"],
                    results=results,
                )
            )
        if progress and (i + 1) % 32 == 0:
            progress(f"{part} {i + 1}/{flights.SIZES[part]} simulations {checked}")
    return rec, checked


def summary(records, arm, method, delay):
    all_rows = [r for r in records if r["arm"] == arm]
    pairs = [
        (r, r["results"][method]["outcomes"][str(delay)])
        for r in all_rows
        if method in r["results"]
    ]

    def subset(group):
        a = [(r, b) for r, b in pairs if r["group"] == group]
        fields = {
            k: evaluate.describe(np.array([b[k] for r, b in a]))
            for k in (
                "travel_m",
                "original_travel_m",
                "from_zero_m",
                "original_limit_ms",
                "limit_ms",
                "end_m",
            )
        }
        return dict(
            n=sum(r["group"] == group for r in all_rows),
            warned=len(a),
            unsettled=sum(b["unsettled"] for r, b in a),
            strike=sum(b["first_ms"] is not None for r, b in a),
            excessive_tilt=sum(b["excessive_tilt"] for r, b in a),
            **fields,
        )

    before = sum(r["first_ms"] >= 0 for r in all_rows)
    persisted = sum(b["first_ms"] is not None and r["first_ms"] >= 0 for r, b in pairs)
    new = [
        r["index"] for r, b in pairs if b["first_ms"] is not None and r["first_ms"] < 0
    ]
    cleared = [
        r["index"] for r, b in pairs if b["first_ms"] is None and r["first_ms"] >= 0
    ]
    return dict(
        n=len(all_rows),
        before=before,
        warned=len(pairs),
        after=before - len(cleared) + len(new),
        persisted=persisted,
        cleared=cleared,
        new=new,
        groups={k: subset(k) for k in ("good", "miss", "strike", "other", "declined")},
    )


def run(
    flights_root, tapes, models, calibration, out, parts, *, verify=False, progress=None
):
    rules, estimators = evaluate.parameters(tapes, models, calibration)
    for part in parts:
        tape = recordings.read(tapes, part)
        source = flights.source(flights_root, part)
        meta = parse((tapes / (part + ".json")).read_bytes())
        if (
            source.inventory()[1] != meta["sources"][part]
            or source.recipe["seed"] != flights.SEED
        ):
            raise ValueError("unexpected driving archive")
        data, n = rows(flights_root, part, tape, rules, estimators, progress)
        report = {
            k: {
                m: {str(d): summary(data, k, m, d) for d in DELAYS}
                for m in evaluate.MAIN
            }
            for k in flights.ARMS
        }
        obj = dict(
            format="progress-intervention-1",
            scope="synthetic",
            source=tape.identity,
            calibration=evaluate.FROZEN,
            code=digest(Path(__file__).read_bytes()),
            evaluator=digest(Path(evaluate.__file__).read_bytes()),
            part=part,
            simulations=n,
            summary=report,
            records=data,
        )
        blob = canonical(obj) + b"\n"
        path = out / (part + ".json")
        if verify:
            if path.read_bytes() != blob:
                raise ValueError("replay result changed")
        else:
            seal(path, blob)
        if progress:
            progress(f"{part} {digest(blob)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("flights_root", "tapes", "models", "calibration", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("parts", choices=flights.SIZES, nargs="+")
    parser.add_argument("--verify", action="store_true")
    run(**vars(parser.parse_args()), progress=lambda x: print(x, flush=True))
