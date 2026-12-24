"""Frozen selector comparison with paired histories and fresh reading errors."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
import numpy as np

from rover_replay.records import digest, canonical, parse, seal
from rover_dynamics import motion, scores
from response_study import evaluate
from . import cache, experts, predict, features

SEEDS = (412031, 281537, 635489)
METRICS = (
    "objective_m",
    "position_m",
    "yaw_rad",
    "average_m",
    "after_zero_m",
    "runout_error_m",
)


def fitted(cache_root, models, alt1, alt2):
    a, b = cache.read(cache_root, "train"), cache.read(cache_root, "tune")
    data = dict(train=a.identity, tune=b.identity)
    if a.recipe["models"] != b.recipe["models"]:
        raise ValueError("specialists changed")
    all_gates = {}
    hashes = {}
    choices = [(models, k, SEEDS[0]) for k in predict.VARIANTS]
    choices.extend((loc, "shared", seed) for loc, seed in zip((alt1, alt2), SEEDS[1:]))
    trainer = digest(Path(__file__).with_name("fit.py").read_bytes())
    for folder, kind, seed in choices:
        path = folder / kind
        gate, info, key = predict.load_gate(path)
        curve = (path / "epochs.jsonl").read_bytes()
        lines = [parse(x) for x in curve.splitlines()]
        if (
            info["kind"] != kind
            or info["config"]
            != dict(
                seed=seed,
                epochs=48,
                batch=256,
                learning_rate=0.004,
                regularization=0.002,
            )
            or info["data"] != data
            or info["models"] != a.recipe["models"]
            or info["training"] != trainer
            or info["curve"] != digest(curve)
            or [x["epoch"] for x in lines] != list(range(1, 49))
            or info["selected"] != min(lines, key=lambda x: x["tune_m"])
        ):
            raise ValueError("selector training contract")
        name = kind if seed == SEEDS[0] else f"shared_{seed}"
        all_gates[name] = gate
        hashes[name] = key
    return a.recipe["models"], data, all_gates, hashes


def heuristic(b):
    x = b.x
    delay = x[:, features.NAMES.index("delay_mean")]
    tau = x[:, features.NAMES.index("time_constant_mean")]
    informative = (np.max(abs(np.diff(b.requests, axis=1)), axis=2) > 0.045).sum(1) >= 2
    fast = (delay + tau < 0.25) & informative
    return np.where(fast[:, None, None], b.forecasts[:, 0], b.forecasts[:, -1])


def evaluate_panel(b, gates):
    results = {}
    weights = {}

    def measure(k, estimate):
        values = evaluate.measure(motion.integrate(estimate), b.actual)
        results[k] = {key: values[key] for key in METRICS}

    for j, key in enumerate(experts.NAMES):
        if key in experts.LOCAL:
            measure(key, b.initial[:, j])
            key = "symmetric_" + key
        measure(key, b.forecasts[:, j])
    measure("heuristic", heuristic(b))
    for k, gate in gates.items():
        w = gate.probabilities(b.x)
        weights[k] = w
        measure(k, predict.combine(b.forecasts[:, gate.arch.select], w))
    return results, weights


def describe(results, quiet, idle):
    if len(idle) != len(quiet) or not idle.any() or idle.all() or np.any(idle & ~quiet):
        raise ValueError("insufficient history variation")
    tables = {}
    for key, r in results.items():
        primary = r["objective_m"]
        tables[key] = dict(
            **scores.describe(r),
            low=scores.distribution(primary[quiet]),
            other=scores.distribution(primary[~quiet]),
            still=scores.distribution(primary[idle]),
            moving=scores.distribution(primary[~idle]),
        )
    return tables


def compare(results, keys=None):
    def paired(k):
        return {s: results[k][s] for s in METRICS[:3]}

    return {
        k: scores.paired(paired("shared"), paired(k))
        for k in (results if keys is None else keys)
        if k != "shared"
    }


def average(panels):
    return {
        k: {m: np.mean([p[k][m] for p in panels.values()], axis=0) for m in METRICS}
        for k in panels[cache.PARTS[0]]
    }


def validate_matching(ref, b):
    if (
        not np.array_equal(ref.requests, b.requests)
        or not np.array_equal(ref.proposal, b.proposal)
        or not np.array_equal(ref.actual, b.actual)
    ):
        raise ValueError("perturbation changed the plan or target")


def run(source, models, alt1, alt2, out, *, verify=False, progress=None):
    def save(path, x):
        if verify:
            if path.read_bytes() != x:
                raise ValueError("different confirmation " + path.name)
        else:
            seal(path, x)

    specialists, data, gates, hashes = fitted(source, models, alt1, alt2)
    summary = {}
    original = None
    for fault in cache.FAULTS:
        dataset = cache.read(source, "confirm", fault)
        if dataset.recipe["models"] != specialists or dataset.identity in data.values():
            raise ValueError("selector confirmation mismatch")
        if original is None:
            original = dataset
            actions = original.rows[cache.PARTS[0]].requests
            _, low = evaluate.exposure(actions)
            still = (actions == 0).all((1, 2))
        panels = {}
        report = {}
        for name, b in dataset.rows.items():
            validate_matching(original.rows[name], b)
            result, weights = evaluate_panel(b, gates)
            panels[name] = result
            arrays = {
                key: np.column_stack([r[m] for m in METRICS])
                for key, r in result.items()
            }
            arrays.update({"w_" + k: v for k, v in weights.items()})
            buf = io.BytesIO()
            np.savez_compressed(buf, **arrays, low=low, still=still)
            payload = buf.getvalue()
            save(out / (fault + "_" + name + ".npz"), payload)
            report[name] = dict(
                sha256=digest(payload),
                methods=describe(result, low, still),
                weights={k: w.mean(0).tolist() for k, w in weights.items()},
                differences=compare(result, ("hybrid", "fixed", "previous")),
            )
        means = average(panels)
        summary[fault] = dict(
            source=dataset.identity,
            panels=report,
            methods=describe(means, low, still),
            differences=compare(means),
        )
        if progress:
            progress(fault + " complete")
    raw = (
        canonical(
            dict(
                format="motion-selection-confirmation-1",
                scope="synthetic",
                data=data,
                specialists=specialists,
                gates=hashes,
                metrics=list(METRICS),
                faults=summary,
                evaluator=digest(Path(__file__).read_bytes()),
                motion_scores=digest(Path(scores.__file__).read_bytes()),
                comparator=digest(Path(evaluate.__file__).read_bytes()),
            )
        )
        + b"\n"
    )
    save(out / "results.json", raw)
    return digest(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "models", "alt1", "alt2", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))
