"""Per-drive errors and paired comparisons for open-loop mobility forecasts."""

from __future__ import annotations

import numpy as np

from .observations import FUTURE, TAIL
from .motion import body_increments


def wrapped(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def errors(path, actual):
    n = len(actual)
    if (
        path.shape != actual.shape
        or path.ndim != 3
        or path.shape[1] not in (FUTURE, FUTURE + TAIL)
        or path.shape[2] != 3
        or not n
        or not np.isfinite(path).all()
        or not np.isfinite(actual).all()
    ):
        raise ValueError("paired predictions")
    delta = path.astype(float) - actual.astype(float)
    dist = np.linalg.norm(delta[:, :, :2], axis=2)
    angle = np.abs(wrapped(delta[:, :, 2]))
    result = dict(
        position_m=dist[:, FUTURE - 1],
        yaw_rad=angle[:, FUTURE - 1],
        average_m=dist[:, :FUTURE].mean(1),
        max_m=dist[:, :FUTURE].max(1),
        peak_yaw_rad=angle[:, :FUTURE].max(1),
    )
    if path.shape[1] == FUTURE + TAIL:
        result.update(after_zero_m=dist[:, -1], after_zero_rad=angle[:, -1])
        predicted = body_increments(path)[:, -1]
        observed = body_increments(actual)[:, -1]
        result["final_speed_error_mps"] = np.linalg.norm(
            predicted[:, :2] - observed[:, :2], axis=1
        )
        result["final_rate_error_radps"] = abs(predicted[:, 2] - observed[:, 2])
        stop = delta[:, FUTURE:, :2] - delta[:, FUTURE - 1 : FUTURE, :2]
        result["runout_error_m"] = np.linalg.norm(stop[:, -1], axis=1)
    return result


def distribution(x):
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("finite drive errors")
    med, p95, p99 = np.percentile(x, [50, 95, 99])
    return dict(
        n=len(x),
        mean=float(np.mean(x)),
        median=float(med),
        p95=float(p95),
        p99=float(p99),
        maximum=float(x.max()),
    )


def describe(values):
    return {k: distribution(x) for k, x in values.items()}


def paired(trial, baseline, *, seed=2731, samples=4000):
    """Same drive IDs and draws for all columns. Caller pairs by input order."""
    if (
        not trial
        or trial.keys() != baseline.keys()
        or type(samples) is not int
        or samples < 100
    ):
        raise ValueError("matched outcomes required")
    names = tuple(trial)
    a = np.column_stack([trial[k] for k in names])
    b = np.column_stack([baseline[k] for k in names])
    if a.shape != b.shape or len(a) < 2 or a.shape[1] != len(names):
        raise ValueError("drive counts")
    delta = a.astype(float) - b.astype(float)
    if not np.isfinite(delta).all():
        raise ValueError("incomplete outcomes")
    rng = np.random.default_rng(seed)
    draws = np.empty((samples, len(names)))
    for start in range(0, samples, 64):
        size = min(64, samples - start)
        pick = rng.integers(0, len(delta), size=(size, len(delta)))
        draws[start : start + size] = delta[pick].mean(1)
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return dict(
        samples=samples,
        seed=seed,
        drives=len(a),
        candidate_minus_reference={
            k: dict(
                mean=float(delta[:, j].mean()),
                interval95=[float(low[j]), float(high[j])],
            )
            for j, k in enumerate(names)
        },
    )
