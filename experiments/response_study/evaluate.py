"""Matched held-out motion errors on flat terrain and changed actuator response."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
import numpy as np

from rover_dynamics import observations as o, predict as earlier, scores, motion
from rover_replay.records import canonical, digest, parse, seal
from . import catalog, drives, encoding, estimate, predict as recurrent

READINGS = 241543
METHODS = ("ideal", "physics", "previous", "refit", "direct", "hybrid")
FAULTS = ("bias", "late")
LEARNED = ("refit", "direct", "hybrid")


def observe(query, fault=None):
    h = encoding.noisy(query.history, READINGS)
    if fault == "bias":
        h = o.History(h.actions, h.encoder, h.gyro + np.float32(0.08))
    elif fault == "late":

        def lag(x):
            return np.concatenate([x[:, :1], x[:, :-1]], axis=1)

        h = o.History(h.actions, lag(h.encoder), lag(h.gyro))
    elif fault is not None:
        raise ValueError("sensor perturbation")
    result = o.Query(h, query.plan)
    result.validate()
    return result


def exposure(past):
    if len(past) < 4 or past.shape[1:] != (20, 2) or not np.isfinite(past).all():
        raise ValueError("request histories")
    level = np.sqrt(np.mean(np.diff(past.astype(float), axis=1) ** 2, axis=(1, 2)))
    mask = np.zeros(len(past), bool)
    mask[np.argsort(level, kind="stable")[: len(past) // 4]] = True
    return level, mask


def check_pair(reference, q):
    if not np.array_equal(
        q.history.actions, reference.history.actions
    ) or not np.array_equal(q.plan, reference.plan):
        raise ValueError("not paired by command history and proposed trajectory")


def forecasts(query, name, models):
    output = []
    for first in range(0, len(query.plan), 128):
        q = query.take(slice(first, first + 128))
        if name == "ideal":
            path = motion.nominal(q)
        elif name == "physics":
            path = estimate.condition(q.history).predict(q.plan).path
        else:
            path = models[name].predict(q).path
        output.append(path)
    return np.concatenate(output)


def measure(path, target):
    result = scores.errors(path, target)
    result["objective_m"] = result["position_m"] + 0.4 * result["yaw_rad"]
    return result


def summarize(errors, low):
    report = {}
    for key, x in errors.items():
        stats = scores.describe(x)
        stats["low_excitation_m"] = scores.distribution(x["objective_m"][low])
        stats["other_m"] = scores.distribution(x["objective_m"][~low])
        report[key] = stats
    return report


def compare(errors):
    def primary(name):
        s = errors[name]
        return {
            k: s[k]
            for k in (
                "objective_m",
                "position_m",
                "yaw_rad",
                "after_zero_m",
                "runout_error_m",
            )
        }

    return {
        name: scores.paired(primary("hybrid"), primary(name))
        for name in ("refit", "direct", "physics", "previous", "ideal")
    }


def combine(panels):
    if tuple(panels) != drives.PAIRED:
        raise ValueError("expected all four paired trials")
    return {
        name: {
            k: np.stack([panel[name][k] for panel in panels.values()]).mean(0)
            for k in panels["reference"][name]
        }
        for name in METHODS
    }


def load(root, folder, previous):
    data = {k: catalog.read(root, k).manifest for k in ("fit", "dev")}
    models = {"previous": earlier.Model.load(previous)}
    if models["previous"].kind != "adaptive":
        raise ValueError("earlier adaptive model required")
    for kind in LEARNED:
        path = folder / kind
        info = parse((path / "model.json").read_bytes())
        if kind == "refit":
            model = earlier.Model.load(path)
            source = {k: info["data"][k]["manifest"] for k in data}
            if (
                model.kind != "adaptive"
                or info["reading_seed"] != READINGS - 2
                or digest((path / "epochs.jsonl").read_bytes()) != info["curve"]
                or digest((path / "population.npz").read_bytes()) != info["population"]
            ):
                raise ValueError("refit estimator contract")
        else:
            model = recurrent.Model.load(path)
            source = info["data"]
            if (
                model.kind != kind
                or digest((path / "training.jsonl").read_bytes()) != info["curve"]
            ):
                raise ValueError("recurrent training history")
        if source != data:
            raise ValueError("matched training and selection sets required")
        models[kind] = model
    return data, models


def run(root, folder, previous, out, *, verify=False, progress=None):
    def publish(path, blob):
        if verify:
            if path.read_bytes() != blob:
                raise ValueError("different motion result " + path.name)
        else:
            seal(path, blob)

    data, models = load(root, folder, previous)
    raw = {}
    reports = {}
    reference = None
    recipes = {
        name: parse((root / name / "recipe.json").read_bytes()) for name in drives.NAMES
    }
    if len({info["seed"] for info in recipes.values()}) != 1:
        raise ValueError("mismatched response seeds")
    for part in drives.PAIRED:
        d = catalog.read(root, part)
        q = observe(d.query)
        if reference is None:
            reference = q
            energy, low = exposure(q.history.actions)
        check_pair(reference, q)
        estimates = {k: forecasts(q, k, models) for k in METHODS}
        errors = {k: measure(x, d.target.path) for k, x in estimates.items()}
        raw[part] = errors
        arrays = dict(truth=d.target.path, low=low, excitation=energy, **estimates)
        stress = {}
        for fault in FAULTS:
            variant = observe(d.query, fault)
            check_pair(reference, variant)
            stats = {}
            for k in LEARNED:
                path = forecasts(variant, k, models)
                stats[k] = measure(path, d.target.path)
                arrays[f"{fault}_{k}"] = path[:, 19]
            stress[fault] = summarize(stats, low)
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        payload = buf.getvalue()
        publish(out / (part + ".npz"), payload)
        reports[part] = dict(
            n=len(q.plan),
            source=d.manifest,
            archive=digest(payload),
            methods=summarize(errors, low),
            differences=compare(errors),
            stress=stress,
        )
        if progress:
            progress(
                f"{part} "
                + str({k: round(v["objective_m"].mean(), 5) for k, v in errors.items()})
            )
    paired = combine(raw)
    files = [
        Path(x.__file__)
        for x in (encoding, estimate, recurrent, earlier, motion, scores)
    ]
    files.append(Path(__file__))
    result = dict(
        format="rolling-response-results-1",
        scope="synthetic",
        data=data,
        reading_seed=READINGS,
        models={k: v.identity for k, v in models.items()},
        parts=reports,
        joint=dict(
            n=len(low), methods=summarize(paired, low), differences=compare(paired)
        ),
        code={p.parent.name + "/" + p.name: digest(p.read_bytes()) for p in files},
    )
    blob = canonical(result) + b"\n"
    publish(out / "results.json", blob)
    return digest(blob)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "folder", "previous", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
