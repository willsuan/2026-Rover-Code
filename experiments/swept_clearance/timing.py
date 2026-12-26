"""Time the full route decision on paired archived stereo frames."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

import numpy as np

from corridor_study import choice, paths
from rover_replay.records import canonical, digest, seal

from . import drive, planner


def stamp():
    return perf_counter_ns(), thread_time_ns()


def measure(name, setup, route, origin, pair):
    suite = setup.suite.survey
    candidate = name == "candidate"
    start = stamp()
    frame = drive.previous.stereo.measure.read(pair)
    survey = stamp()
    if candidate:
        prediction = suite.models["agreement"].predict(frame)
        inferred = stamp()
        plan = planner.select(
            route, origin, frame.patch.preview, prediction, setup.residuals
        ).proposal
    else:
        mask = suite.contour(drive.previous.RULE, frame)
        inferred = stamp()
        plan = choice.resolve(
            "detour", route, origin, frame.patch.preview, setup.settings, contour=mask
        )
    end = stamp()
    points = np.array([start, survey, inferred, end])
    return plan, np.vstack([np.diff(points, axis=0), points[-1] - points[0]]) * 1e-6


def describe(rows):
    # One median per road prevents counting repeated exposures as new draws.
    values = np.median(np.asarray(rows), axis=1)
    return {
        kind: {
            phase: dict(
                p50_ms=float(np.median(values[:, j, k])),
                p95_ms=float(np.percentile(values[:, j, k], 95)),
            )
            for j, phase in enumerate(("stereo", "contour", "search", "total"))
        }
        for k, kind in enumerate(("wall", "thread_cpu"))
    }


def run(setup, repo, repeats=3):
    if not 1 <= repeats <= 30:
        raise ValueError("timing repeats")
    inputs = [
        (
            paths.Route(**row["cases"]["selected"]["reference"]),
            raw["origin"][0],
            raw["pair"][0],
            row["cases"],
        )
        for row, raw in repo.read()
    ]
    names = ("selected", "candidate")
    rows = {name: [] for name in names}
    for route, origin, pair, _ in inputs[:8]:
        for name in names:
            measure(name, setup, route, origin, pair)
    for i, (route, origin, pair, references) in enumerate(inputs):
        for name in names:
            rows[name].append([])
        for j in range(repeats):
            for name in names[:: -1 if (i + j) % 2 else 1]:
                out, value = measure(name, setup, route, origin, pair)
                old = references[name]["arms"][drive.previous.METHOD]["summary"]
                knots = None if out.knots is None else list(out.knots)
                if (
                    old["declined"] != out.held
                    or old["knots_m"] != knots
                    or old["clearance_m"] != out.chosen_gap
                ):
                    raise ValueError("different timed route decision")
                rows[name][-1].append(value)
    return dict(
        format="swept-timing-1",
        scope="synthetic",
        drives=len(inputs),
        repeats=repeats,
        source=repo.inventory()[1],
        script=digest(Path(__file__).read_bytes()),
        policies={k: describe(v) for k, v in rows.items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    drive.arguments(p)
    p.add_argument("report", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    setup = drive.Setup.open(a)
    repo = drive.store(a.out, "smoke" if a.smoke else "A", setup)
    data = canonical(run(setup, repo, a.repeats)) + b"\n"
    seal(a.report, data)
    print(digest(data))


if __name__ == "__main__":
    main()
