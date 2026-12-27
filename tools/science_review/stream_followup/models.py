"""Prespecified optical regressions. The model sees only training targets and optical data."""

from __future__ import annotations

import numpy as np

from ..calibration.pls import response_path
from ..stream_study.study import WAVES


# Array offsets on the reviewed one-nm grid.
A, B, C, D = (int(np.flatnonzero(WAVES == band)[0]) for band in (254, 300, 365, 420))
PLANNED = (
    "pls",
    "floor",
    "line",
    "origin",
    "ratio",
    "shape",
    "multishape",
    "median",
    "hybrid",
)


EXPLORATORY = ("post_switch", "post_zero", "post_taper", "post_bounds")
ALL = (*PLANNED, *EXPLORATORY)


def zero_intercept(train, y, test):
    """Two unconstrained PLS directions with the intercept fixed at zero."""
    first = train.T @ y
    second = train.T @ (train @ first)
    directions = np.column_stack([first, second])
    scales = np.linalg.norm(directions, axis=0)
    if not scales[0]:
        return np.zeros(len(test))
    directions /= np.where(scales > 0, scales, 1)
    basis, singular, _ = np.linalg.svd(directions, full_matrices=False)
    keep = singular > np.finfo(float).eps * max(train.shape) * singular[0]
    q = basis[:, keep]
    return test @ q @ np.linalg.lstsq(train @ q, y, rcond=None)[0]


def positive_line(x, y, z):
    """Least squares over a nonnegative intercept and slope with positive inputs."""
    xc = x - x.mean()
    energy = xc @ xc
    if np.ptp(x) == 0 or energy == 0:
        return np.full(len(z), y.mean())
    slope = (xc @ (y - y.mean())) / energy
    if slope <= 0:
        return np.full(len(z), y.mean())
    intercept = y.mean() - slope * x.mean()
    if intercept <= 0:
        return z * ((x @ y) / (x @ x))
    return intercept + z * slope


def _shape_design(spectra, bands):
    return np.log(spectra[:, bands] / spectra[:, A, None])


def shape(train, y, test, bands=(C,)):
    """Fit a log ratio with Huber loss and an unpenalized intercept."""
    x = _shape_design(train, bands)
    t = np.log(y / train[:, A])
    weights = np.ones(len(train))
    penalty = np.eye(len(bands)) * (len(train) * 0.01)
    for _ in range(30):
        norm = weights.sum()
        xc = (weights @ x) / norm
        tc = (weights @ t) / norm
        centered = x - xc
        gram = centered.T * weights
        slope = np.linalg.solve(gram @ centered + penalty, gram @ (t - tc))
        offset = tc - xc @ slope
        residual = np.abs(t - (offset + x @ slope))
        weights = 0.10 / np.maximum(0.10, residual)
    return test[:, A] * np.exp(offset + _shape_design(test, bands) @ slope)


def outside(train, test):
    """Return indicators of low and high extrapolation in the single UV channel."""
    return test[:, A] < train[:, A].min(), test[:, A] > train[:, A].max()


def predict(train, y, test):
    """No imputation, adaptation to test rows or optical clipping."""
    x, y, z = (np.asarray(a, dtype=np.float64) for a in (train, y, test))
    if (
        x.ndim != 2
        or z.ndim != 2
        or x.shape[1] != len(WAVES)
        or z.shape[1] != len(WAVES)
        or len(x) < 3
        or not len(z)
        or y.shape != (len(x),)
    ):
        raise ValueError("Expected aligned HF459 arrays on the 250–700 nm grid")
    if not all(np.isfinite(a).all() for a in (x, y, z)):
        raise ValueError("Expected finite spectra and training targets")
    if np.any(y <= 0) or any(np.any(a[:, [A, B, C, D]] <= 0) for a in (x, z)):
        raise ValueError("Ratios require positive training targets and selected bands")

    with np.errstate(over="raise", invalid="raise", divide="raise", under="raise"):
        # Evaluate the fitted affine PLS function at zero for the post-hoc taper.
        path, _ = response_path(x, y, np.vstack([z, np.zeros(x.shape[1])]), 2)
        baseline, intercept = path[:-1, -1], path[-1, -1]
        floor = np.maximum(baseline, 0.0)
        two = shape(x, y, z)
        low, high = outside(x, z)
        scaled = z[:, [A, B, C]] * np.median(y[:, None] / x[:, [A, B, C]], axis=0)
        a = x[:, A]
        origin = z[:, A] * ((a @ y) / (a @ a))
        ratios = y / a
        result = {
            "pls": baseline,
            "floor": floor,
            "line": positive_line(a, y, z[:, A]),
            "origin": origin,
            "ratio": scaled[:, 0],
            "shape": two,
            "multishape": shape(x, y, z, (B, C, D)),
            "median": np.median(scaled, axis=1),
            "hybrid": np.where(low | high, two, floor),
            "post_switch": np.where(low, origin, baseline),
            "post_zero": zero_intercept(x, y, z),
            "post_taper": baseline - intercept * np.maximum(0.0, 1.0 - z[:, A] / a.min()),
            "post_bounds": np.clip(baseline, ratios.min() * z[:, A], ratios.max() * z[:, A]),
        }
    if not all(np.isfinite(p).all() for p in result.values()):
        raise ValueError("Non-finite prediction")
    return result
