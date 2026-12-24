"""Threshold whole-drive maxima on controls which finished successfully."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from rover_replay.records import canonical, digest, parse, seal
from . import evidence, features, model, recordings

METHODS = (*features.BASELINES, *model.MODELS)
TARGET = 0.99


def peaks(quiet, signal):
    if (
        signal.ndim != 2
        or signal.shape != (len(quiet), len(evidence.TIMES))
        or not np.isfinite(signal).all()
        or quiet.dtype != np.dtype("?")
        or quiet.sum() < 100
    ):
        raise ValueError("too few complete negative examples")
    return float(np.quantile(signal[quiet].max(1), TARGET, method="higher"))


def alarms(signal, threshold, active):
    if (
        signal.shape != active.shape
        or active.dtype != np.dtype("?")
        or signal.shape[1] != len(evidence.TIMES)
        or not np.isfinite(signal).all()
        or not np.isfinite(threshold)
    ):
        raise ValueError("warning sequence")
    high = (signal > threshold) & active
    return np.where(high.any(1), evidence.TIMES[high.argmax(1)], -1)


def parameters(source, folder):
    a = recordings.read(source, "fit")
    b = recordings.read(source, "tune")
    models = {}
    keys = {}
    for kind in model.MODELS:
        net, meta, key = model.load(folder, kind)
        raw = (folder / kind / "loss.jsonl").read_bytes()
        table = [parse(x) for x in raw.splitlines()]
        if (
            a.identity != meta["fit"]
            or b.identity != meta["tune"]
            or meta["epochs"] != 60
            or meta["seed"] != 690589
            or meta["training"]
            != digest(Path(__file__).with_name("train.py").read_bytes())
            or digest(raw) != meta["curve"]
            or [r["epoch"] for r in table] != list(range(1, 61))
            or min(table, key=lambda x: x["tune"]) != meta["selected"]
        ):
            raise ValueError("warning estimator provenance")
        models[kind] = net
        keys[kind] = key
    return models, keys


def signals(x, estimators):
    features_now = features.describe(x)
    return {
        **features.baselines(features_now),
        **{k: m.scores(features_now) for k, m in estimators.items()},
    }


def derive(source, models):
    estimators, keys = parameters(source, models)
    sample = recordings.read(source, "calibration")
    results = {}
    for name, values in signals(sample.inputs, estimators).items():
        cut = peaks(sample.quiet, values)
        a = alarms(values, cut, sample.active)
        results[name] = dict(
            threshold=cut,
            positive_on_good=int(((a >= 0) & sample.quiet).sum()),
            early=int(((a >= 0) & (a <= evidence.END_EARLY) & sample.missed).sum()),
        )
    info = dict(
        format="progress-calibration-1",
        scope="synthetic",
        models=keys,
        source=sample.identity,
        n=len(sample.quiet),
        good=int(sample.quiet.sum()),
        miss=int(sample.missed.sum()),
        target=TARGET,
        rules=results,
        code=digest(Path(__file__).read_bytes()),
    )
    return canonical(info) + b"\n", estimators


def run(source, models, out, *, verify=False):
    blob, _ = derive(source, models)
    if verify:
        if out.read_bytes() != blob:
            raise ValueError("progress calibration changed")
    else:
        seal(out, blob)
    return digest(blob)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "models", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))
