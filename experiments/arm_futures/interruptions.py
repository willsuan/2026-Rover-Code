"""Hold the observed lift fixed and intervene after the selected command."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np
from active_grasp import calibrate, demo
from grasp_revisit import recording as R, trial as G
from rover_replay.records import canonical, digest
from . import (
    candidates as C,
    decide,
    learn,
    models as M,
    replay,
    score,
    trajectory,
    trial,
)

CONDITIONS = ("nominal", "slip", "stuck")
COUNT = 48


@contextmanager
def intervention(key):
    """Isolated simulator process only. No release program or monitor is modified."""
    if key == "nominal":
        yield
        return
    if key not in CONDITIONS:
        raise ValueError("unknown transfer fault")
    original = G.guard_trial.transfer

    def execute(*args, **kwargs):
        result = original(*args, fault=key, **kwargs)
        if result["fault"] != key or not result["injected"]:
            raise ValueError("missed intervention")
        return result

    with patch.object(G.guard_trial, "transfer", execute):
        yield


def trigger(trace, key):
    if key == "nominal":
        return None
    phase = "depart" if key == "slip" else "lower"
    return next(sample[0] for sample in trace if sample[1] == phase)


def measure(item, d, expected, history, mark, condition):
    with intervention(condition):
        result, witness = trial.launch(item, d)
    actual = trial.prefix(result)
    if (
        digest(canonical(actual)) != expected["prefix"]
        or not np.array_equal(C.telemetry(actual), history)
        or witness is None
    ):
        raise ValueError("changed departure or missing witness")
    nominal = expected["outcome"]
    summary = trial.outcome(d, result, witness, nominal["visible"])
    if condition == "nominal" and summary != nominal:
        raise ValueError("different nominal transfer")
    if condition != "nominal" and result["fault"] != condition:
        raise ValueError("incorrect interruption")
    at = trigger(result["trace"], condition)
    error = (
        float(np.linalg.norm(summary["xy_mm"] - mark)) if summary["verified"] else None
    )
    return actual, dict(
        transfer=summary["transfer"],
        phase=result["outcome"],
        reason=result["reason"],
        witness=witness["phase"],
        witness_reason=witness.get("reason"),
        verified=summary["verified"],
        unintended_contact=summary["unintended_contact"],
        lost=summary["lost"],
        within_5=summary["verified"] and error <= 5,
        elapsed_ms=result["elapsed_ms"],
        trigger_ms=at,
        since_trigger_ms=result["elapsed_ms"] - at if at is not None else None,
        terminal_error_mm=error,
        drift_mm=summary["drift_mm"],
    )


def record(part, i, dataset, policies, b, pilot):
    row = dataset.rows[i]
    obs = dataset.observations.select(slice(i, i + 1))
    index = (i + 3) % len(M.MARKERS)
    goal = M.requested(obs.state)[:, index : index + 1]
    pred = decide.predict(policies, "latent", obs, goal)
    slot = int(pred.choice(obs.mask).item())
    info = dict(
        index=i,
        part=part,
        seed=row["scene"]["seed"],
        capture=row["capture"],
        marker_index=index,
    )
    if slot < 0:
        # These nominal cohorts contain no interrupted pre-departure lifts.
        # Never erase one if a source comparison changes in the future.
        if row["rollouts"] or row["prefix"] is not None:
            raise ValueError("unexpected interruption before departure")
        return dict(**info, slot=None), None
    item = trial.fixture(part, i, pilot)
    camera = calibrate.unpack(item)
    plan = C.propose(*camera, b)
    d = plan.bank[slot]
    if (
        digest(canonical(camera[0])) != row["capture"]
        or not np.array_equal(plan.state, obs.state[0].numpy())
        or not np.array_equal(plan.images, obs.images[0].numpy())
        or not np.array_equal(plan.actions / M.UNIT, obs.actions[0].numpy())
    ):
        raise ValueError("changed observation")
    forecast = replay.ranked(pred, obs, C.axes(d), slot)["values"][slot]
    paths = {
        k: v[0, slot].tolist() for k, v in trajectory.predict(obs, policies).items()
    }
    # Selection and all forecasts are fixed before the three physical labels.
    expected = dict(prefix=row["prefix"], outcome=row["rollouts"][slot])
    marker = C.axes(d) @ M.MARKERS[index]
    cases = {}
    for key in CONDITIONS:
        actual, cases[key] = measure(
            item, d, expected, obs.history[0].numpy(), marker, key
        )
    detail = dict(
        **info, slot=slot, prefix=row["prefix"], forecast=forecast, cases=cases
    )
    return detail, (item, d, actual, paths)


def instrument(detail, trace):
    item, d, actual, paths = trace
    prefix = None
    branches = {}
    n = len(actual)
    for key in CONDITIONS:
        case = detail["cases"][key]
        with intervention(key):
            samples, hit = demo.replay(item, d, case["transfer"])
        if prefix is None:
            prefix = samples[:n]
        elif prefix != samples[:n]:
            raise ValueError("changed illustrated lift")
        branches[key] = dict(**case, trace=samples[n:], impact=hit)
    for sample, raw in zip(prefix, actual, strict=True):
        if len(raw) == 16:
            sample.update(jaw_effort_n=raw[13:15], trim_m=raw[15])
    return dict(
        format="interrupted-release-example-v1",
        scope="synthetic",
        approval=False,
        scene=detail["seed"],
        part=detail["part"],
        index=detail["index"],
        capture=detail["capture"],
        marker_index=detail["marker_index"],
        marker_m=replay.world(M.MARKERS[detail["marker_index"]], np.eye(2)),
        slot=detail["slot"],
        prefix=prefix,
        prefix_sha256=detail["prefix"],
        forecast=detail["forecast"],
        forecast_steps=list(trajectory.STEPS),
        forecast_m=paths,
        conditions=branches,
        **demo.frame(item),
    )


def summarize(rows):
    active = [r for r in rows if r["slot"] is not None]
    if not active:
        raise ValueError("no physically paired commands")
    groups = {}
    for key in CONDITIONS:
        events = [r["cases"][key] for r in active]
        totals = {
            k: sum(v[k] for v in events)
            for k in ("verified", "unintended_contact", "lost", "within_5")
        }
        other = sum(
            not (v["verified"] or v["unintended_contact"] or v["lost"]) for v in events
        )
        errors = {}
        for k in trial.FIELDS[2:5]:
            predictions = np.array([r["forecast"]["events"][k] for r in active])
            labels = np.array([r["cases"][key][k] for r in active], float)
            errors[k] = score.reliability(predictions, labels)
        groups[key] = dict(
            n=len(rows),
            holds=len(rows) - len(active),
            mechanical=len(active),
            **totals,
            other_failure=other,
            witness=dict(Counter(v["witness"] for v in events)),
            reasons=dict(Counter(v["reason"] or "none" for v in events)),
            risk=errors,
            elapsed_since_fault_ms=np.quantile(
                [v["since_trigger_ms"] for v in events], [0.5, 0.95]
            ).tolist()
            if key != "nominal"
            else None,
        )
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    trial.arguments(p)
    p.add_argument("policies", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    learn.configure()
    b = trial.readers(a)
    cv.setNumThreads(0)
    policies = learn.Policies.read(a.policies, b.key, a.pilot)
    example = None
    rows, archives, groups = {}, {}, {}
    for part in ("matched", "appearance"):
        dataset = learn.Dataset.read(a.root, part, b, a.pilot)
        archives[part] = dataset.key
        rows[part] = []
        for i in range(4 if a.pilot else COUNT):
            detail, trace = record(part, i, dataset, policies, b, a.pilot)
            rows[part].append(detail)
            if (
                example is None
                and trace is not None
                and all(
                    case["verified"] == (key == "nominal")
                    for key, case in detail["cases"].items()
                )
            ):
                data = instrument(detail, trace)
                example = R.save(
                    a.output / "example.json", canonical(data) + b"\n", a.verify
                )
            if (i + 1) % 8 == 0:
                print(part, i + 1, flush=True)
        groups[part] = summarize(rows[part])
        print(part, {k: v["reasons"] for k, v in groups[part].items()}, flush=True)
    doc = dict(
        format="post-departure-interventions-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        policies=policies.key,
        implementation=digest(Path(__file__).read_bytes()),
        archives=archives,
        groups=groups,
        rows=rows,
        illustration=example,
    )
    print(R.save(a.output / "report.json", canonical(doc) + b"\n", a.verify))


if __name__ == "__main__":
    main()
