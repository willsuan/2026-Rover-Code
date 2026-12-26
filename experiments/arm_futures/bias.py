"""Learn one offset per lift, shared across every candidate release."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
import math
from pathlib import Path

import numpy as np
import torch

from grasp_revisit import recording as R
from rover_replay.records import canonical, digest, parse
from . import candidates as C, decide, learn, models as M, trial

METHODS = ("state", "servo", "fused")
SIZE = C.STATE + math.prod(C.HISTORY)
RIDGE = 0.1
COVERAGE = 0.90


def vectors(obs):
    """Geometry and actuator readings only. Candidate endpoints are added later."""
    x = obs.state.double().numpy()
    h = obs.history.double().numpy().reshape(len(x), -1)
    v = np.concatenate((x, h), axis=1)
    if v.shape != (len(x), SIZE) or not np.isfinite(v).all():
        raise ValueError("incomplete lift")
    return v


def select(x, method):
    if method not in METHODS or x.ndim != 2 or x.shape[1] != SIZE:
        raise ValueError("unknown correction or measurements")
    groups = []
    if method != "servo":
        groups.append(x[:, : C.STATE] / math.sqrt(C.STATE))
    if method != "state":
        groups.append(x[:, C.STATE :] / math.sqrt(SIZE - C.STATE))
    return np.concatenate(groups, axis=1) / math.sqrt(len(groups))


def kernel(x, y):
    dot = x @ y.T
    a = np.square(x).sum(1)
    b = np.square(y).sum(1)
    d = np.sqrt(3.0 * np.maximum(0.0, a[:, None] + b[None, :] - 2.0 * dot))
    return (1 + dot) + (1 + d) * np.exp(-d)


def factor(x):
    regularized = kernel(x, x) + RIDGE * np.eye(len(x))
    return np.linalg.solve(np.linalg.cholesky(regularized), np.eye(len(x)))


def measured(dataset):
    obs = dataset.observations
    labels = dataset.outcomes.numpy()
    ok = obs.mask.numpy() & (labels[..., 2] > 0.5)
    return labels[..., :2].astype(float) * M.UNIT, ok


def expected(obs):
    return obs.actions[..., 2:].double().numpy() * M.UNIT


def targets(dataset):
    actual, ok = measured(dataset)
    initial = expected(dataset.observations)
    keep = ok.any(1)
    if not keep.any():
        raise ValueError("no verified release")
    errors = np.where(ok[..., None], actual - initial, 0.0)
    return keep, errors.sum(1)[keep] / ok.sum(1)[keep, None]


def maxima(actual, pred, ok):
    if (
        actual.shape != pred.shape
        or actual.shape != (*ok.shape, 2)
        or ok.dtype != np.bool_
    ):
        raise ValueError("invalid verified release set")
    error = np.linalg.norm(actual - pred, axis=-1)
    highest = np.where(ok, error, 0.0).max(1)[ok.any(1)]
    if not len(highest) or not np.isfinite(highest).all():
        raise ValueError("missing verification")
    return highest


def calibrate(errors, scales, pilot):
    if (
        errors.ndim != 1
        or scales.shape != errors.shape
        or not np.isfinite(errors).all()
        or not np.isfinite(scales).all()
        or (errors < 0).any()
        or (scales <= 0).any()
    ):
        raise ValueError("bad error scale")
    n = len(errors)
    rank = math.ceil(COVERAGE * (n + 1))
    if n == 0 or (not pilot and rank > n):
        raise ValueError("no finite calibration rank")
    rank = min(rank, n)
    return dict(
        n=n,
        rank=rank,
        constant_mm=float(np.sort(errors)[rank - 1]),
        multiplier_mm=float(np.sort(errors / scales)[rank - 1]),
    )


@dataclass(frozen=True)
class Forecast:
    offset_mm: np.ndarray
    terminal_mm: np.ndarray
    scale: np.ndarray
    radius_mm: np.ndarray

    def rank(self, goals):
        if (
            goals.ndim != 3
            or goals.shape[0] != len(self.terminal_mm)
            or goals.shape[-1] != 2
            or not torch.isfinite(goals).all()
            or goals.norm(dim=-1).max() > 1.5
        ):
            raise ValueError("unsupported release marker")
        positions = torch.from_numpy(self.terminal_mm)
        difference = goals.double()[:, :, None, :] - positions[:, None, :, :] / M.UNIT
        return decide.Prediction(
            -difference.square().sum(-1) / M.TEMPERATURE, positions
        )


@dataclass(frozen=True)
class Corrector:
    method: str
    mean: np.ndarray
    dev: np.ndarray
    fit: np.ndarray
    lower_inv: np.ndarray
    alpha: np.ndarray
    constant_mm: float
    multiplier_mm: float

    def predict(self, obs):
        x = ((vectors(obs) - self.mean) / self.dev).clip(-5.0, 5.0)
        features = select(x, self.method)
        weights = kernel(features, self.fit)
        offset = weights @ self.alpha
        terminal = expected(obs) + offset[:, None, :]
        factorized = weights @ self.lower_inv.T
        var = 2.0 + RIDGE + np.square(features).sum(1) - np.square(factorized).sum(1)
        if (var < RIDGE - 1e-7).any() or not np.isfinite(var).all():
            raise ValueError("inconsistent scale")
        scale = np.sqrt(var)
        return Forecast(offset, terminal, scale, scale * self.multiplier_mm)


def fit(train, dev, pilot):
    if train.key == dev.key or {r["capture"] for r in train.rows} & {
        r["capture"] for r in dev.rows
    }:
        raise ValueError("overlapping correction sets")
    valid, y = targets(train)
    x = vectors(train.observations)[valid]
    mean = x.mean(0)
    std = x.std(0).clip(0.01)
    standardized = ((x - mean) / std).clip(-5, 5)
    arrays = dict(mean=mean, dev=std, features=standardized)
    limits = {}
    actual, ok = measured(dev)
    for method in METHODS:
        inputs = select(standardized, method)
        inv = factor(inputs)
        alpha = inv.T @ (inv @ y)
        arrays[method] = alpha
        model = Corrector(method, mean, std, inputs, inv, alpha, 0, 0)
        result = model.predict(dev.observations)
        errors = maxima(actual, result.terminal_mm, ok)
        limits[method] = calibrate(errors, result.scale[ok.any(1)], pilot)
    return arrays, limits


def identity(key, pilot):
    return dict(
        format="common-release-bias-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        methods=list(METHODS),
        coverage=COVERAGE,
        penalty=RIDGE,
        prior=learn.identity(key, pilot),
        implementation=digest(Path(__file__).read_bytes()),
    )


def train(root, output, readers, pilot, verify):
    training = learn.Dataset.read(root, "fit", readers, pilot)
    development = learn.Dataset.read(root, "dev", readers, pilot)
    arrays, limits = fit(training, development, pilot)
    payload = io.BytesIO()
    np.savez_compressed(payload, **arrays)
    doc = dict(
        **identity(readers.key, pilot),
        training=training.key,
        development=development.key,
        starts=len(arrays["features"]),
        limits=limits,
        weights=R.save(output / "bias.npz", payload.getvalue(), verify),
    )
    print(doc["starts"], limits, flush=True)
    return R.save(output / "bias.json", canonical(doc) + b"\n", verify)


def load(folder, key, pilot=False):
    raw = (folder / "bias.json").read_bytes()
    doc = parse(raw)
    data = (folder / "bias.npz").read_bytes()
    if (
        raw != canonical(doc) + b"\n"
        or any(doc.get(k) != v for k, v in identity(key, pilot).items())
        or digest(data) != doc["weights"]
        or doc["training"] == doc["development"]
        or not 1 <= doc["starts"] <= trial.SIZES["fit"]
        or set(doc["limits"]) != set(METHODS)
    ):
        raise ValueError("different correction model")
    n = doc["starts"]
    expected_shapes = dict(mean=(SIZE,), dev=(SIZE,), features=(n, SIZE))
    expected_shapes.update(dict.fromkeys(METHODS, (n, 2)))
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(expected_shapes):
            raise ValueError("unknown model weights")
        arrays = dict(archive)
    for name, shape in expected_shapes.items():
        value = arrays[name]
        if (
            value.shape != shape
            or value.dtype != np.float64
            or not np.isfinite(value).all()
        ):
            raise ValueError("malformed correction")
    if (arrays["dev"] < 0.01).any() or (np.abs(arrays["features"]) > 5).any():
        raise ValueError("invalid scaling")
    estimators = {}
    for name in METHODS:
        config = doc["limits"][name]
        r, m = config["constant_mm"], config["multiplier_mm"]
        if not 0 <= r < 1000.0 or not 0 <= m < 1000.0:
            raise ValueError("invalid radius scale")
        x = select(arrays["features"], name)
        estimators[name] = Corrector(
            name, arrays["mean"], arrays["dev"], x, factor(x), arrays[name], r, m
        )
    return estimators, doc, digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    trial.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    learn.configure()
    b = trial.readers(a)
    result = train(a.root, a.output, b, a.pilot, a.verify)
    if load(a.output, b.key, a.pilot)[2] != result:
        raise ValueError("different correction archive")
    print(result)


if __name__ == "__main__":
    main()
