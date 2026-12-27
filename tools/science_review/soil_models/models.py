"""Small, unscaled regression paths. Every data-dependent quantity is fit on train."""

from __future__ import annotations

import numpy as np

from ..calibration.pls import response_path
from ..soil_study.transfer import PENALTIES as ORIGINAL
from ..soil_study.transfer import ridge_path


PENALTIES = np.array([10.0**-i for i in range(13)])
COMPONENTS = [*range(1, 25), 32]
BANDWIDTHS = [0.01, 0.1, 1.0, 10.0, 100.0]
SETTINGS = {
    "mean": [{}],
    "brightness": [{}],
    "ridge_original_grid": [{"penalty": float(p)} for p in PENALTIES[: len(ORIGINAL)]],
    "ridge": [{"penalty": float(p)} for p in PENALTIES],
    "pls": [{"components": k} for k in COMPONENTS],
    "rbf": [{"b": b, "penalty": float(p)} for b in BANDWIDTHS for p in PENALTIES],
}
FAMILIES = ("mean", "brightness", "ridge", "pls", "rbf")


def brightness(train, y, query):
    """OLS with intercept on a single feature, the band average."""
    signal = train.mean(axis=1)
    if np.ptp(signal) == 0:
        return np.full(len(query), y.mean())
    x = signal - signal.mean()
    slope = (x @ (y - y.mean())) / (x @ x)
    return y.mean() + slope * (query.mean(axis=1) - signal.mean())


def pls_path(train, y, query):
    path, _ = response_path(train, y, query, COMPONENTS[-1])
    return path[:, np.array(COMPONENTS) - 1]


def squared_distances(a, b):
    a2 = np.sum(a * a, axis=1)
    b2 = np.sum(b * b, axis=1)
    return np.maximum(a2[:, None] + b2[None, :] - 2 * (a @ b.T), 0.0)


def kernel_path(train, y, query):
    """Gaussian ridge with an unpenalized intercept and train-only length scale."""
    x0 = train.mean(axis=0)
    x = train - x0
    d2 = squared_distances(x, x)
    np.fill_diagonal(d2, 0)
    pairs = d2[np.triu_indices(len(x), k=1)]
    if not np.any(pairs > 0):
        raise ValueError("no positive training distances")
    scale = np.median(pairs[pairs > 0])
    test_d2 = squared_distances(query - x0, x)
    target = y - y.mean()
    paths = []
    for b in BANDWIDTHS:
        gram = np.exp(-b * d2 / scale)
        cross = np.exp(-b * test_d2 / scale)
        column = gram.mean(axis=0)
        centered = gram - column[None, :] - column[:, None] + column.mean()
        # Each query uses only its own distances to train, never other queries.
        cross = cross - column[None, :] - cross.mean(axis=1, keepdims=True) + column.mean()
        values, vectors = np.linalg.eigh(centered)
        denom = np.maximum(values[:, None], 0.0) + centered.trace() * PENALTIES
        dual = (vectors.T @ target)[:, None] / denom
        paths.append((cross @ vectors) @ dual + y.mean())
    return np.column_stack(paths)


def paths(train, y, query):
    """Return one prediction column per setting, in the same order as SETTINGS."""
    linear = ridge_path(train, y, query, PENALTIES)
    result = {
        "mean": np.full((len(query), 1), y.mean()),
        "brightness": brightness(train, y, query)[:, None],
        "ridge_original_grid": linear[:, : len(ORIGINAL)],
        "ridge": linear,
        "pls": pls_path(train, y, query),
        "rbf": kernel_path(train, y, query),
    }
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("non-finite prediction")
    return result
