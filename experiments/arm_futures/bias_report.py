"""Compare a common release correction with the original same-start policies."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import torch
from active_grasp import summary
from grasp_revisit import recording as R
from rover_replay.records import canonical, digest, seal

from . import bias, decide, decompose, learn, models as M, score, trial

BASELINES = ("geometry", "ridge", "residual", "direct", "latent", "distilled")


def validate(inventory, policy):
    if any(inventory[k] != policy.meta[k] for k in ("training", "development")):
        raise ValueError("different fitting archives")


def coverage(highest, radius):
    hit = highest <= radius
    return dict(
        covered=int(hit.sum()),
        n=len(hit),
        radius_mm=np.quantile(radius, [0.5, 0.95]).tolist(),
        mean_radius_mm=float(radius.mean()),
        max_miss_mm=float(np.maximum(highest - radius, 0).max()),
    )


@torch.inference_mode()
def rankings(observation, models, policy):
    goals = M.requested(observation.state)
    forecasts = {k: v.predict(observation) for k, v in models.items()}
    predictions = {k: decide.predict(policy, k, observation, goals) for k in BASELINES}
    predictions.update({name: result.rank(goals) for name, result in forecasts.items()})
    choices = {k: p.choice(observation.mask).numpy() for k, p in predictions.items()}
    return goals.numpy() * M.UNIT, choices, forecasts


def evaluate(data, models, policy):
    goals, choices, forecasts = rankings(data.observations, models, policy)
    actual, ok = bias.measured(data)
    geometry = bias.expected(data.observations)
    base = decompose.decompose(geometry, actual, ok)
    methods, events = {}, {}
    for name, selected in choices.items():
        outcome, error = score.event_rates(data.rows, selected, goals)
        stats = score.stats(outcome, error, selected)
        events[name] = outcome
        if name in forecasts:
            pred = forecasts[name]
            highest = bias.maxima(actual, pred.terminal_mm, ok)
            fixed = np.full_like(highest, models[name].constant_mm)
            values = decompose.decompose(pred.terminal_mm, actual, ok)
            if not np.allclose(values["change"], base["change"], atol=1e-8, rtol=1e-8):
                raise ValueError("common correction changed action differences")
            stats.update(
                variable=coverage(highest, pred.radius_mm[ok.any(1)]),
                fixed=coverage(highest, fixed),
                verified_options=int(ok.sum()),
                endpoint_mae_mm=float(
                    np.linalg.norm((pred.terminal_mm - actual)[ok], axis=1).mean()
                ),
                multiple_verified=len(values["shared"]),
                mean_mm2={k: float(v.mean()) for k, v in values.items()},
                shared_minus_geometry_mm2=summary.estimate(
                    values["shared"] - base["shared"], percent=False
                ),
            )
        methods[name] = stats
    pairs = {
        k + "_minus_" + other: score.contrast(events[k], events[other])
        for k in forecasts
        for other in (*BASELINES, "state", "servo")
        if k != other and (k == "fused" or other in ("geometry", "ridge", "residual"))
    }
    return dict(
        starts=len(data.rows),
        requests=int(choices["geometry"].size),
        methods=methods,
        paired_pp=pairs,
        vs_geometry={
            k: score.adverse(data.rows, events[k], events["geometry"])
            for k in forecasts
        },
    )


def measure(data, models, pilot):
    obs = data.observations
    goals = M.requested(obs.state)
    active = np.flatnonzero(obs.mask.sum(1).numpy() >= 2)
    if not len(active):
        raise ValueError("missing transfer alternatives")
    timings = {k: [] for k in bias.METHODS}
    for i, index in enumerate(np.resize(active, 12 if pilot else 135)):
        j = i % len(M.MARKERS)
        x = obs.select(slice(index, index + 1))
        goal = goals[index : index + 1, j : j + 1]
        keys = bias.METHODS
        for k in keys[i % len(keys) :] + keys[: i % len(keys)]:
            wall, cpu = perf_counter_ns(), process_time_ns()
            selected = models[k].predict(x).rank(goal).choice(x.mask)
            dt = [(process_time_ns() - cpu) * 1e-6, (perf_counter_ns() - wall) * 1e-6]
            if not x.mask[0, int(selected.item())]:
                raise ValueError("unavailable option")
            if i >= 9:
                timings[k].append(dt)
    return dict(
        archive=data.key,
        quantiles=[0.5, 0.95],
        columns=["cpu_ms", "wall_ms"],
        n=len(timings["fused"]),
        times={
            k: np.quantile(v, [0.50, 0.95], axis=0).tolist() for k, v in timings.items()
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    trial.arguments(p)
    p.add_argument("policies", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--timing", action="store_true")
    a = p.parse_args()
    if a.timing and a.verify:
        p.error("host timing cannot be recomputed exactly")
    learn.configure()
    b = trial.readers(a)
    nets = learn.Policies.read(a.policies, b.key, a.pilot)
    models, doc, key = bias.load(a.policies, b.key, a.pilot)
    validate(doc, nets)
    common = dict(
        pilot=a.pilot,
        scope="synthetic",
        approval=False,
        model=key,
        policies=nets.key,
        code=digest(Path(__file__).read_bytes()),
        scoring=digest(Path(score.__file__).read_bytes()),
        decomposition=digest(Path(decompose.__file__).read_bytes()),
    )
    if a.timing:
        dataset = learn.Dataset.read(a.root, "matched", b, a.pilot)
        result = measure(dataset, models, a.pilot)
        report = dict(format="common-release-timing-v1", **common, **result)
        seal(a.output, canonical(report) + b"\n")
        print(result)
        return
    archives, groups = {}, {}
    for part in ("matched", "appearance", "negative"):
        data = learn.Dataset.read(a.root, part, b, a.pilot)
        if data.key in (doc["training"], doc["development"]):
            raise ValueError("held-out identity")
        archives[part] = data.key
        if part == "negative":
            if data.observations.mask.any() or any(r["rollouts"] for r in data.rows):
                raise ValueError("invalid non-target trials")
            groups[part] = dict(
                n=len(data.rows), wrong_tool=sum(r["wrong_tool"] for r in data.rows)
            )
        else:
            groups[part] = evaluate(data, models, nets)
            print(part, {k: v["within_5"] for k, v in groups[part]["methods"].items()})
    report = dict(
        format="common-release-score-v1", **common, groups=groups, archives=archives
    )
    print(R.save(a.output, canonical(report) + b"\n", a.verify))


if __name__ == "__main__":
    main()
