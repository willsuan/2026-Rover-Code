"""Evaluate the fixed fallback from one survey. Skip the unused second proposal."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from corridor_study import choice
from rover_replay.records import canonical, digest, parse, seal
from . import drive, gate, planner, rescue_study as study, rescue_timing, timing


def choose(bank, route, origin, pair, *, eager=False):
    """Return the selected source and original unmodified proposal.

    This shortcut applies only to fallback. Effort and learned selectors can
    still switch between two departing routes and must compute both.
    """
    setup = bank.setup
    sensor = setup.suite.survey
    frame = drive.previous.stereo.measure.read(pair)
    preview = frame.patch.preview
    prediction = sensor.models["agreement"].predict(frame)
    view = planner.select(route, origin, preview, prediction, setup.residuals)
    plan = view.proposal
    possible = plan.held and plan.reason in gate.CLEARANCE_HOLDS
    if not eager and not possible:
        return "candidate", plan

    earlier = choice.resolve(
        "detour",
        route,
        origin,
        preview,
        setup.settings,
        contour=sensor.contour(drive.previous.RULE, frame),
    )
    if possible:
        rules = gate.evaluate(
            route, origin, earlier, view, setup.residuals, bank.weights
        )
        if rules["fallback"] == "selected":
            return "selected", earlier
    return "candidate", plan


def check(row, source, plan):
    # A blank choice set means an unchanged swept departure.
    expected = row["choices"].get("fallback", "candidate")
    ref = row["plans"][expected]
    if (
        expected != source
        or ref["held"] != plan.held
        or ref["reason"] != plan.reason
        or ref["command"] != drive.reference_key(plan.command)
        or ref["offsets"] != (None if plan.knots is None else list(plan.knots))
        or ref["support"] != plan.support
        or ref["demand"] != plan.demand
    ):
        raise ValueError("different fallback request")


def inputs(bank, root, report):
    if (
        report["format"] != "swept-rescue-results-1"
        or report["gate"] != bank.key
        or report["pilot"]
    ):
        raise ValueError("expected the E and F score")
    for name in study.BLOCKS:
        repo = study.survey_store(bank, root, name)
        if repo.inventory()[1] != report["sources"][name]["screen"]:
            raise ValueError("changed parked inputs")
        for row, raw in repo.read():
            i = row["index"]
            course, _ = drive.previous.S.course(
                repo.recipe["seed"], repo.recipe["part"], i
            )
            yield f"{name}/{i}", (course.route, raw["origin"], raw["pair"]), row


def run(bank, root, source):
    records = list(inputs(bank, root, parse(source)))
    if len(records) != 512:
        raise ValueError("incomplete timing panel")
    times = {name: [[] for _ in records] for name in ("eager", "deferred")}

    def measure(mode, sensors, row):
        start = timing.stamp()
        selected, proposal = choose(bank, *sensors, eager=mode == "eager")
        end = timing.stamp()
        check(row, selected, proposal)
        return np.subtract(end, start)

    for _, sensors, row in records[:8]:
        for mode in times:
            measure(mode, sensors, row)
    for j in range(3):
        for i, (_, sensors, row) in enumerate(records):
            for mode in reversed(times) if (i + j) % 2 else times:
                times[mode][i].append(measure(mode, sensors, row))
        print("Verified pass", j + 1, flush=True)

    def summary(indices):
        labels = [records[i][0] for i in indices]
        values = {k: np.asarray(rows)[indices] for k, rows in times.items()}
        saved = np.median(values["eager"], axis=1) - np.median(
            values["deferred"], axis=1
        )
        return dict(
            clocks={k: rescue_timing.describe(v, labels) for k, v in values.items()},
            faster=int((saved[:, 0] > 0).sum()),
            median_elapsed_saving_ms=float(np.median(saved[:, 0]) * 1e-6),
        )

    required = [
        row["plans"]["candidate"]["reason"] in gate.CLEARANCE_HOLDS
        for _, _, row in records
    ]
    return dict(
        format="swept-fallback-timing-1",
        scope="synthetic",
        source=digest(source),
        script=digest(Path(__file__).read_bytes()),
        repeats=3,
        all=summary(list(range(len(records)))),
        needed=summary([i for i, need in enumerate(required) if need]),
        skipped=summary([i for i, need in enumerate(required) if not need]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    study.arguments(parser)
    parser.add_argument("score", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.pilot:
        parser.error("requires the E and F comparison")
    report = run(study.Study.open(args), args.out, args.score.read_bytes())
    data = canonical(report) + b"\n"
    seal(args.output, data)
    print(digest(data))


if __name__ == "__main__":
    main()
