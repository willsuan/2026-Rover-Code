"""Time two-route selection and the swept planner on identical archived inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from corridor_study import choice, paths
from rover_replay.records import canonical, digest, parse, seal

from . import drive, gate, gate_fit, gate_score, planner, timing


def measure(setup, weights, route, origin, pair):
    bank = setup.suite.survey
    start = timing.stamp()
    # Shared image processing, no duplicate disparity audit or record keeping.
    frame = drive.previous.stereo.measure.read(pair)
    output = bank.models["agreement"].predict(frame)
    tuned = bank.contour(drive.previous.RULE, frame)
    old = choice.resolve(
        "detour", route, origin, frame.patch.preview, setup.settings, contour=tuned
    )
    new = planner.select(route, origin, frame.patch.preview, output, setup.residuals)
    proposed = timing.stamp()
    decisions = gate.evaluate(route, origin, old, new, setup.residuals, weights)
    end = timing.stamp()
    a, b, c = np.array([start, proposed, end])
    return old, new.proposal, decisions, np.array([b - a, c - b, c - a]) * 1e-6


def check(plan, reference):
    row = reference["arms"][drive.previous.METHOD]["summary"]
    shifts = list(plan.knots) if plan.knots is not None else None
    if (
        plan.held != row["declined"]
        or shifts != row["knots_m"]
        or plan.chosen_gap != row["clearance_m"]
    ):
        raise ValueError("different timed route")


def describe(rows):
    values = np.median(np.asarray(rows), axis=1)
    return {
        method: {
            name: dict(
                p50_ms=float(np.median(values[:, j, k])),
                p95_ms=float(np.percentile(values[:, j, k], 95)),
            )
            for j, name in enumerate(
                ("candidate", "both_proposals", "ranking", "total_gate")
            )
        }
        for k, method in enumerate(("wall", "thread_cpu"))
    }


def baseline(setup, route, origin, pair, reference):
    plan, elapsed = timing.measure("candidate", setup, route, origin, pair)
    check(plan, reference)
    return elapsed[-1]


def run(setup, repo, weights, earlier, repeats):
    if not 1 <= repeats <= 30:
        raise ValueError("timing repeats")
    inputs = [
        (
            paths.Route(**row["cases"]["selected"]["reference"]),
            raw["origin"][0],
            raw["pair"][0],
            row,
        )
        for row, raw in repo.read()
    ]
    for route, origin, pair, _ in inputs[:8]:
        measure(setup, weights, route, origin, pair)
        timing.measure("candidate", setup, route, origin, pair)
    values = []
    for route, origin, pair, row in inputs:
        label = f"{repo.recipe['block']}/{row['index']}"
        values.append([])
        for j in range(repeats):
            first = (j + row["index"]) % 2 == 0
            if first:
                trial = baseline(setup, route, origin, pair, row["cases"]["candidate"])
            old, new, selected, times = measure(setup, weights, route, origin, pair)
            if not first:
                trial = baseline(setup, route, origin, pair, row["cases"]["candidate"])
            check(old, row["cases"]["selected"])
            check(new, row["cases"]["candidate"])
            if any(
                (selected[rule] == "selected") != (label in earlier[rule])
                for rule in gate.RULES
            ):
                raise ValueError("different timed selection")
            values[-1].append(np.vstack([trial, times]))
    return describe(values)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    drive.arguments(p)
    for name in ("model", "outcomes", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    setup = drive.Setup.open(a)
    raw = a.outcomes.read_bytes()
    outcomes = parse(raw)
    smoke = outcomes["smoke"]
    weights, key = gate_fit.load(a.model, setup, smoke)
    if outcomes["format"] != "swept-gate-results-1" or outcomes["model"] != key:
        raise ValueError("different gate outcome record")
    name = "smoke" if smoke else gate_score.PRIMARY[0]
    repo = drive.store(a.out, name, setup)
    earlier = outcomes["conditions"][name]["earlier"]
    data = (
        canonical(
            dict(
                format="swept-gate-timing-1",
                scope="synthetic",
                smoke=smoke,
                block=name,
                cases=repo.recipe["groups"],
                repeats=a.repeats,
                source=repo.inventory()[1],
                outcomes=digest(raw),
                script=digest(Path(__file__).read_bytes()),
                times=run(setup, repo, weights, earlier, a.repeats),
            )
        )
        + b"\n"
    )
    seal(a.report, data)
    print(digest(data))


if __name__ == "__main__":
    main()
