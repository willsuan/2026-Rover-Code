"""Set independent healthy thresholds and measure paired detection on new drives."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np

from rover_dynamics.episodes import MATCHED, inventory
from rover_dynamics.observations import dataset, Query
from rover_dynamics.predict import Model
from rover_dynamics.scores import paired, errors
from rover_replay.records import canonical, digest, parse, seal
from .evidence import channels, statistics, odds
from .metrics import limit
from .predict import Panel
from .signals import KINDS, PRIMARY, Perturbations, load, observe

NETS = ("pointwise", "temporal", "hard")
NAMES = ("residual", "discriminant", *NETS)
SEEDS = {"calibration": 9061, "test": 9067, **{k: 9073 for k in MATCHED}}


def panel(root, meta, motion):
    required = {
        k: dict(manifest=meta[k]["manifest"], episodes=meta[k]["drives"])
        for k in ("dev", "fit")
    }
    base = Model.load(motion)
    if (
        base.kind != "adaptive"
        or parse((Path(motion) / "model.json").read_bytes())["data"] != required
    ):
        raise ValueError("mobility prior or development data mismatch")
    nets = {}
    settings = None
    for key in NETS:
        path = Path(root) / key
        model = Panel.load(path)
        info = parse((path / "model.json").read_bytes())
        raw = (path / "curve.jsonl").read_bytes()
        rows = [parse(line) for line in raw.splitlines()]
        recipe = info["recipe"]
        shared = {k: v for k, v in recipe.items() if k not in ("kind", "hard")}
        if settings is None:
            settings = shared
        if (
            info["data"] != {k: meta[k] for k in ("fit", "dev")}
            or info["curve"] != digest(raw)
            or not rows
            or len(rows) != recipe["epochs"]
            or any(
                r["epoch"] != i + 1
                or r["objective"] != r["detection"] - 0.02 * r["development"]
                for i, r in enumerate(rows)
            )
            or max(rows, key=lambda x: x["objective"]) != info["selected"]
            or recipe["kind"] != ("temporal" if key == "hard" else key)
            or recipe["hard"] != (0.15 if key == "hard" else 0.0)
            or settings != shared
        ):
            raise ValueError("model training mismatch")
        if nets:
            first = nets[NETS[0]]
            if not np.array_equal(model.filter, first.filter) or any(
                not np.array_equal(v, getattr(first.checks, k))
                for k, v in vars(model.checks).items()
            ):
                raise ValueError("conventional checks differ")
        nets[key] = model
    return base, nets


def provenance(training, evaluation):
    common = None
    seeds = {}
    inputs = {}
    for name in ("fit", "dev", *SEEDS):
        group = "training" if name in ("fit", "dev") else "evaluation"
        root = Path(training if group == "training" else evaluation)
        spec, _, identity = inventory(root / name, name)
        other = {
            k: v
            for k, v in spec.items()
            if k not in ("partition", "episodes", "chunk", "seed")
        }
        if common is None:
            common = other
        if common != other or seeds.setdefault(group, spec["seed"]) != spec["seed"]:
            raise ValueError("generation parameters disagree")
        inputs[name] = dict(
            manifest=identity, seed=spec["seed"], drives=spec["episodes"]
        )
    if (
        seeds["training"] == seeds["evaluation"]
        or len({inputs[k]["drives"] for k in MATCHED}) != 1
    ):
        raise ValueError("independent seed and paired groups required")
    return inputs


def scores(history, nets):
    ref = nets["temporal"]
    x = channels(history, ref.filter)
    result = ref.checks.scores(statistics(x))
    for key, m in nets.items():
        result[key] = np.concatenate(
            [odds(m.net.logits(x[i : i + 384])) for i in range(0, len(x), 384)]
        )
    return result


def calibrate(past, nets):
    if past.partition != "calibration":
        raise ValueError("calibration histories only")
    draw = Perturbations.draw(len(past.actions), SEEDS["calibration"])
    readings = observe(past, draw, "healthy")
    values = scores(readings, nets)
    return {k: limit(v) for k, v in values.items()}, values


def subset(a, which):
    x = a[which]
    return dict(n=len(x), mean=float(x.mean()) if len(x) else None)


def counts(flag, moving, position, yaw):
    if (
        flag.dtype != np.bool_
        or moving.dtype != np.bool_
        or flag.shape != moving.shape
        or position.shape != moving.shape
        or yaw.shape != moving.shape
        or not len(flag)
        or not np.isfinite(position).all()
        or not np.isfinite(yaw).all()
    ):
        raise ValueError("misaligned monitoring decisions")
    return dict(
        n=len(flag),
        alerts=int(flag.sum()),
        fraction=float(flag.mean()),
        moving=subset(flag, moving),
        stationary=subset(flag, ~moving),
        unflagged_position_m=subset(position, ~flag),
        unflagged_yaw_rad=subset(yaw, ~flag),
    )


def assess(past, truth, base, nets, limits):
    if (
        past.partition == "calibration"
        or past.partition not in SEEDS
        or past.fingerprint != truth.manifest
        or past.partition != truth.split
        or not np.array_equal(past.actions, truth.query.history.actions)
    ):
        raise ValueError("incompatible historical and held-out observations")
    n = len(past.actions)
    moving = np.any(past.actions != 0, axis=(1, 2))
    draw = Perturbations.draw(n, SEEDS[past.partition])
    labels = KINDS if past.partition == "test" else PRIMARY
    records = {"moving": moving}
    outcomes = {}
    decisions = {k: [] for k in NAMES}
    for label in labels:
        history = observe(past, draw, label)
        values = scores(history, nets)
        # The known plan and reference appear only in the consequence score.
        p = base.predict(Query(history, truth.query.plan))
        e = errors(p.path, truth.target.path)
        pos, yaw = e["position_m"], e["yaw_rad"]
        records[label + "_position_m"] = pos
        records[label + "_yaw_rad"] = yaw
        trials = {}
        for name in NAMES:
            flag = values[name] > limits[name]
            records[label + "_" + name] = values[name]
            trials[name] = counts(flag, moving, pos, yaw)
            if label in PRIMARY:
                decisions[name].append(flag)
        outcomes[label] = dict(
            position_m=float(pos.mean()), yaw_rad=float(yaw.mean()), checks=trials
        )
    rates = {}
    comparison = {}
    for name in NAMES:
        alerts = np.stack(decisions[name])
        rates[name] = dict(healthy=alerts[0], sensitivity=alerts[1:].mean(0))
        comparison[name] = dict(
            healthy=float(rates[name]["healthy"].mean()),
            sensitivity=float(rates[name]["sensitivity"].mean()),
        )
    pairs = {
        name: paired(rates["temporal"], rates[name])
        for name in NAMES
        if name != "temporal"
    }
    return dict(
        drives=n,
        moving=int(moving.sum()),
        by_condition=outcomes,
        primary=comparison,
        temporal_vs=pairs,
    ), records


def report(training, evaluation, motion, models):
    inputs = provenance(training, evaluation)
    base, nets = panel(models, inputs, motion)
    cal = load(evaluation, "calibration")
    limits, original = calibrate(cal, nets)
    archive = {"calibration_" + k: v for k, v in original.items()}
    results = {}
    commands = None
    for key in ("test", *MATCHED):
        past = load(evaluation, key)
        truth = dataset(evaluation, key)
        if key == "reference":
            commands = (past.actions, truth.query.plan)
        elif key in MATCHED and not all(
            np.array_equal(x, y)
            for x, y in zip(commands, (past.actions, truth.query.plan), strict=True)
        ):
            raise ValueError("unmatched control profiles")
        result, raw = assess(past, truth, base, nets, limits)
        results[key] = result
        archive.update({key + "_" + k: v for k, v in raw.items()})
    blob = io.BytesIO()
    np.savez_compressed(blob, **archive)
    summary = dict(
        scope="synthetic-history-diagnostics",
        inputs=inputs,
        seeds=SEEDS,
        motion=base.identity,
        models={k: v.identity for k, v in nets.items()},
        quantile=0.99,
        limits=limits,
        results=results,
        archive=digest(blob.getvalue()),
    )
    return summary, blob.getvalue()


def evaluate(training, evaluation, motion, models, output, *, verify=False):
    result, raw = report(training, evaluation, motion, models)
    output = Path(output)
    if not verify:
        output.mkdir(parents=True, exist_ok=False)
    for name, value in (
        ("scores.npz", raw),
        ("report.json", canonical(result) + b"\n"),
    ):
        if verify:
            if (output / name).read_bytes() != value:
                raise ValueError("diagnostic evidence mismatch")
        else:
            seal(output / name, value)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("training", type=Path)
    p.add_argument("evaluation", type=Path)
    p.add_argument("motion", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    r = evaluate(
        a.training, a.evaluation, a.motion, a.models, a.output, verify=a.verify
    )
    print(canonical(r["results"]["test"]["primary"]).decode())


if __name__ == "__main__":
    main()
