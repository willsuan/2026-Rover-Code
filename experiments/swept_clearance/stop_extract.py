"""Reconstruct one small simulator regression from its verified source."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
from rover_replay.records import canonical, digest, seal
from . import drive, replay, score, stop_example, stop_trial, warning, warning_score


def build(setup, root, road="B/129"):
    recipe, package, arrays, source = replay.fetch(setup, root, road)
    name = "candidate"
    i = recipe["arms"].index(name)
    row = package["cases"][name]
    raw = {k: v[i] for k, v in arrays.items()}
    course, options = drive.previous.S.course(
        recipe["seed"], recipe["part"], row["index"]
    )
    start, pair = drive.previous.stereo.parked(course, options)
    plans = drive.survey(course.route, start, pair, setup, (name,))
    score.check_route(*plans[name], row, raw)
    _, calls, _ = score.replay(recipe, name, setup, course.route, row, raw)
    boxes = row["sweep"]["boxes"]
    sensors = {
        k: raw[k] for k in ("intended", "origin", "applied", "feedback", "motion")
    }
    _, stream = warning_score.observations(sensors, boxes, calls)
    readings = list(stream)
    alarms = warning.first_alerts(readings)
    original, trials = stop_trial.interventions(
        course, raw, stop_trial.schedule(alarms)
    )
    commands = raw["commands"]
    indices = np.flatnonzero(np.r_[True, (commands[1:] != commands[:-1]).any(axis=1)])
    return dict(
        format="swept-stop-example-1",
        scope="synthetic",
        road=road,
        arm=name,
        source=source,
        residuals=setup.key,
        sensors=dict(
            origin=start.tolist(),
            boxes=boxes,
            intended=raw["intended"].tolist(),
            applied=raw["applied"][:calls].tolist(),
            feedback=raw["feedback"][:calls].tolist(),
            body_velocity=[r.velocity.tolist() for r in readings],
        ),
        simulator=dict(
            scene=asdict(course.ground),
            motor=course.motor,
            ticks=len(commands),
            changes=[[int(i), *commands[i].tolist()] for i in indices],
        ),
        expected=dict(
            alarms=alarms,
            reference=original.key,
            cuts={str(t): trial.recording.key for t, trial in trials.items()},
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    drive.arguments(p)
    p.add_argument("fixture", type=Path)
    p.add_argument("--road", choices=stop_example.EXAMPLES, default="B/129")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = canonical(build(drive.Setup.open(args), args.out, args.road)) + b"\n"
    if args.verify:
        if data != args.fixture.read_bytes():
            raise ValueError(f"different {args.road} example")
    else:
        seal(args.fixture, data)
    print(len(data), digest(data))


if __name__ == "__main__":
    main()
