"""Count every request and paired change in physical and reported outcomes."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import cv2 as cv
import numpy as np
from active_grasp.summary import estimate
from grip_recourse.bench import describe
from rover_replay.records import canonical, digest

from . import ledger as B, planner as P, trial as L

BASE = "fixed"


def observation(flags, states):
    hit = flags["within_5"]
    metrics = dict(flags)
    for k, s in states.items():
        confirmed = s == "confirmed"
        metrics[k + "_true"] = hit and confirmed
        metrics[k + "_false"] = not hit and confirmed
        metrics[k + "_missed"] = hit and not confirmed
    return {k: int(v) for k, v in metrics.items()}


def paired(values, reference):
    delta = np.subtract(values, reference)
    return dict(
        gains=np.flatnonzero(delta > 0).tolist(),
        losses=np.flatnonzero(delta < 0).tolist(),
        difference_pp=estimate(delta),
    )


def branch(row, method):
    return row["results"].get(row["plan"]["choices"][method])


def summarized(values):
    if not values:
        return None
    return dict(
        n=len(values),
        mean=float(np.mean(values)),
        median_p95=np.quantile(values, [0.5, 0.95]).tolist(),
    )


def burden(rows, method):
    """Transfer time ends at the original stop. Sensor waiting is separate."""
    timings, deltas, turns = [], [], []
    reasons = {case: Counter() for case in L.CASES}
    for row in rows:
        value = branch(row, method)
        if value is None:
            continue
        elapsed = value["raw"]["hold_ms"]
        if elapsed is not None:
            timings.append(elapsed)
        for case, entry in value["observed"].items():
            reasons[case][entry["answer"]["decision"]["reason"]] += 1
        prior = branch(row, BASE)
        if (
            prior is not None
            and row["plan"]["choices"][BASE] != row["plan"]["choices"][method]
        ):
            base = prior["raw"]["hold_ms"]
            if base is not None and elapsed is not None:
                deltas.append(elapsed - base)
            plan = row["plan"]
            a, b = (
                plan["actions"][plan["choices"][k]]["command"]["turn"]
                for k in (BASE, method)
            )
            turns.append(abs(b - a))
    return dict(
        simulated_ms=summarized(timings),
        changed_ms=summarized(deltas),
        changed_abs_turn_rad=summarized(turns),
        reference_reasons={k: dict(v) for k, v in reasons.items()},
    )


def tally(rows, env):
    totals, vectors, changes = {}, {}, {}
    for method in P.POLICIES:
        pairs = [B.outcomes(row, method, env.models.profile.optical) for row in rows]
        values = [observation(*pair) for pair in pairs]
        trials = {k: np.array([record[k] for record in values]) for k in values[0]}
        vectors[method] = trials
        summary = {k: int(entries.sum()) for k, entries in trials.items()}
        totals[method] = dict(
            counts=summary,
            execution=burden(rows, method),
            states={k: dict(Counter(s[k] for _, s in pairs)) for k in B.TESTS},
            changed=np.flatnonzero(trials["changed"]).tolist(),
        )
        if method != BASE:
            changes[method] = {
                k: paired(trials[k], vectors[BASE][k])
                for k in (
                    "initial_5",
                    "within_5",
                    "unintended_contact",
                    "lost",
                    "nominal_true",
                    "nominal_false",
                    "moved_true",
                    "moved_false",
                    "common_true",
                    "common_false",
                )
            }
    for field, baseline in vectors[BASE].items():
        actual = vectors["combined"][field] - baseline
        expected = vectors["turn"][field] + vectors["contact"][field] - 2 * baseline
        if not np.array_equal(actual, expected):
            raise ValueError("unexpected interaction between disjoint routes")
    return dict(
        starts=len(rows),
        distinct_executions=sum(len(row["results"]) for row in rows),
        earlier=dict(Counter(row["plan"]["grip"]["outcome"] for row in rows)),
        reconsidered=[
            row["index"] for row in rows if row["plan"]["reconsidered"] is not None
        ],
        wrist_triggered=[
            row["index"]
            for row in rows
            if row["plan"]["wrist"] and row["plan"]["wrist"]["trigger"]
        ],
        methods=totals,
        changes=changes,
    )


def duration(dt):
    x = np.asarray(dt, float)
    if x.shape != (2,) or not np.all(np.isfinite(x) & (x >= 0)):
        raise ValueError("invalid clock reading")
    return x


def contrast(pairs):
    if not pairs:
        return None
    a = np.stack([p[0] for p in pairs])
    b = np.stack([p[1] for p in pairs])
    delta = a - b
    return dict(
        reference=describe(a),
        combined=describe(b),
        saved={
            name: estimate(delta[:, j], percent=False)
            for j, name in enumerate(("cpu_ms", "wall_ms"))
        },
    )


def timings(rows, clocks):
    planning, active, prepares, totals = [], [], [], []
    post = {k: [] for k in L.CASES}
    prepared = {k: [] for k in L.CASES}
    eager = []
    charged = {k: [] for k in L.CASES}
    for row, clock in zip(rows, clocks, strict=True):
        plan = row["plan"]
        chosen = plan["choices"]["combined"]
        if (clock["prepare"] is not None) != bool(plan["actions"]) or set(
            clock["results"]
        ) != set(row["results"]):
            raise ValueError("wrong action timing coverage")
        for k, entries in clock["results"].items():
            if set(entries) != set(row["results"][k]["observed"]):
                raise ValueError("wrong observation timing coverage")
            for item in entries.values():
                duration(item["combined"])
                duration(item["reference"])
                duration(item["prepared"])
        baseline = duration(clock["planning"]["reference"])
        current = duration(clock["planning"]["combined"])
        planning.append((baseline, current))
        if chosen != plan["choices"][BASE]:
            active.append(planning[-1])
        setup = np.zeros(2)
        if clock["prepare"] is not None:
            setup = duration(clock["prepare"])
            prepares.append(setup)
        total = current.copy()
        with_setup = current + setup
        # Use the identical selected action for both timed observers. Each
        # action is represented once, even when four policies agree on it.
        for key, data in clock["results"].get(chosen, {}).items():
            old = duration(data["reference"])
            fast = duration(data["combined"])
            post[key].append((old, fast))
            ready = duration(data["prepared"])
            prepared[key].append((old, ready))
            charged[key].append((old, ready + setup))
            if key == "nominal":
                total += fast
                with_setup += ready
        totals.append(total)
        eager.append(with_setup)
    return dict(
        planning=contrast(planning),
        altered=contrast(active),
        setup=describe(prepares),
        post={key: contrast(items) for key, items in post.items()},
        prepared={key: contrast(items) for key, items in prepared.items()},
        charged={key: contrast(items) for key, items in charged.items()},
        combined_nominal_all=describe(totals),
        prepared_nominal_all=describe(eager),
    )


def summarize(root, pilot):
    env = L.Context.load()
    groups, costs = {}, {}
    for part in L.SIZES:
        rows, records, identity = B.load(root, part, pilot, env)
        groups[part] = dict(identity=identity, **tally(rows, env))
        costs[part] = timings(rows, records)
        print(part, groups[part]["changes"]["combined"]["nominal_true"])
    report = dict(
        format="arm-pipeline-summary-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        groups=groups,
        model=env.models.model_sha256,
        scoring=digest(Path(__file__).read_bytes()),
    )
    return report, costs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    L.T.O.arguments(p)
    args = p.parse_args()
    cv.setNumThreads(1)
    result, costs = summarize(args.root, args.pilot)
    receipt = B.O.save(
        args.root / "report.json", canonical(result) + b"\n", args.verify
    )
    timing = dict(
        format="arm-pipeline-timing-v1",
        scope="synthetic",
        approval=False,
        pilot=args.pilot,
        receipt=receipt,
        groups=costs,
    )
    print(
        receipt,
        B.O.save(args.root / "timing.json", canonical(timing) + b"\n", args.verify),
    )


if __name__ == "__main__":
    main()
