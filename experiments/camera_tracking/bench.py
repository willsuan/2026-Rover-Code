"""Profile complete searches from matched, previously recorded camera histories.

Do not update the rover state with an alternative plan during this replay.
The closed-loop study scores the effect of executing the different actions.
"""

from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
import argparse
import platform

import numpy as np
from rover_replay.records import digest, parse, canonical, seal
from trajectory_study import planner, route, trials
from visual_motion import scene, evaluate as summary
from visual_response import window, features, evaluate
from . import policy, archive, audit, simulate


ARMS = ("fixed", "identified", *features.KINDS)
# Five reference epochs, including motion onset and the last two active commands.
BLOCKS = (0, 26, 44, 62, 70)
BATCHES = (21, 3, 21, 3)


def order(i):
    seq = tuple(ARMS[(j + i) % 5] for j in (0, 1, 4, 2, 3))
    return seq if i % 10 < 5 else seq[::-1]


@dataclass(frozen=True)
class Case:
    target: route.Target
    commands: np.ndarray
    motion: np.ndarray
    previous: np.ndarray | None

    def query(self):
        def pad(x):
            y = np.zeros((1, 20, x.shape[1]), "f4")
            n = min(len(x), 20)
            if n:
                y[0, -n:] = x[-n:]
            return y

        return policy.Query(
            window.History(pad(self.commands), pad(self.motion)), self.target
        )


def cases(row, x, taper):
    # Validate all offers and measurements before choosing any of the prefixes.
    n, _ = audit.inspect("camera", row, x, None, taper)
    law = row["arms"]["camera"]["summary"]
    reference = audit.reference(route.Route(**row["reference"]), law, taper)
    for k in BLOCKS:
        j = k // route.INTERVALS
        if j >= n:
            continue
        target = reference.target(k, x["feedback"][j])
        prior = None
        if j:
            old = reference.target(k - route.INTERVALS, x["feedback"][j - 1])
            prior = route.reference_plan(old, trials.GAINS)
        u = np.zeros((k, 2), "f4")
        if k:
            u[:] = (
                x["commands"][: k * simulate.BLOCK]
                .reshape(k, simulate.BLOCK, 2)
                .mean(1)
            )
        yield Case(target, u, x["motion"][:k].copy(), prior)


class Clock:
    def __init__(self, base):
        self.base = base
        self.condition = None
        self.calls = []

    def prepare(self, name, obs):
        if self.condition is not None:
            raise ValueError("expected a single history fit")
        t = perf_counter_ns()
        evaluate_proposals, missing = self.base.prepare(name, obs)
        self.condition = perf_counter_ns() - t

        def forecast(plans):
            start = perf_counter_ns()
            reply = evaluate_proposals(plans)
            self.calls.append((len(plans), perf_counter_ns() - start))
            return reply

        return forecast, missing

    def report(self, clock):
        if self.condition is None or tuple(n for n, _ in self.calls) != BATCHES:
            raise ValueError("changed search layout")
        clock["condition"].append(self.condition)
        for count, dt in self.calls:
            clock[f"plans_{count}"].append(dt)
        clock["all_predictions"].append(sum(t for _, t in self.calls))


def measure(method, model, case, times):
    name = method if model is None else "learned"
    if (
        method not in ARMS
        or (method in features.KINDS) != (model is not None)
        or (model is not None and model.kind != method)
    ):
        raise ValueError("predictor mismatch")
    t = perf_counter_ns()
    answer = policy.decision(
        name, case.target, case.commands, case.motion, case.previous, model
    )
    elapsed = perf_counter_ns() - t
    times["decision"].append(elapsed)

    # Trace the same solve separately. Logging and comparison must not inflate
    # the end-to-end latency.
    clock = Clock(policy.Predictor(name, model))
    trace = planner.select(
        name,
        case.query(),
        clock,
        0,
        previous=case.previous,
        gains=trials.GAINS,
        search=trials.SEARCH,
    )
    clock.report(times)
    if (
        answer.candidates != sum(BATCHES)
        or trace.candidates != answer.candidates
        or answer.objective != trace.objective
        or not np.isfinite(answer.objective)
        or answer.missing
        or trace.missing
        or not np.array_equal(answer.requests, trace.requests)
        or not np.array_equal(answer.predicted, trace.predicted)
    ):
        raise ValueError("timed search changed the selected action")
    return answer


def latency(timers):
    report = {}
    for key, t in timers.items():
        a = np.asarray(t, dtype=float) / 1e6
        if (a <= 0).any():
            raise ValueError("invalid time")
        report[key] = {
            **summary.stats(a),
            "over_20ms": int((a >= 20).sum()),
            "over_100ms": int((a >= 100).sum()),
            "over_200ms": int((a >= 200).sum()),
        }
    return report


def compare(models, repo):
    times = {k: defaultdict(list) for k in ARMS}
    taper = repo.recipe["settings"]["taper"]
    hits = []
    for row, raw in repo.read():
        values = {k: x[0] for k, x in raw.items()}
        for case in cases(row, values, taper):
            ids = {}
            for arm in order(len(hits)):
                result = measure(arm, models.get(arm), case, times[arm])
                ids[arm] = scene.identify(
                    [result.requests, result.predicted, np.asarray([result.objective])]
                )
            hits.append([row["index"], case.target.interval, ids])
        if row["index"] % 16 == 0:
            print(row["index"], len(hits), flush=True)
    if not hits or any(len(x["decision"]) != len(hits) for x in times.values()):
        raise ValueError("no matched decisions")
    return hits, {k: latency(t) for k, t in times.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("drives", "samples", "weights", "selection", "report", "timing"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    trained, raw = evaluate.select(a.samples, a.weights, pilot=a.pilot)
    if raw != a.selection.read_bytes():
        raise ValueError("different development result")
    repo = archive.source(a.drives, "combined", "camera", pilot=a.pilot)
    hits, speeds = compare(trained, repo)
    source = repo.inventory()[1]
    record = dict(
        format="camera-decision-cost-1",
        scope="synthetic",
        pilot=a.pilot,
        archive=source,
        selection=digest(raw),
        chosen=parse(raw)["chosen"],
        decisions=hits,
        batches=BATCHES,
        trace=digest(Path(audit.__file__).read_bytes()),
        code=digest(Path(__file__).read_bytes()),
    )
    data = canonical(record) + b"\n"
    if a.verify:
        if data != a.report.read_bytes():
            raise ValueError("different trajectory or proposed action")
    else:
        seal(a.report, data)
    table = dict(
        comparison=digest(data),
        host=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        elapsed_ms=speeds,
    )
    seal(a.timing, canonical(table) + b"\n")
    print(digest(data), len(hits))
    for k in ARMS:
        print(k, speeds[k]["decision"])


if __name__ == "__main__":
    main()
