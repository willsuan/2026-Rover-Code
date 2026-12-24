"""Paired endpoint errors and within-recording block resampling."""

from __future__ import annotations

import numpy as np

from .dataset import STEPS, wrap


NAMES = ("position_m", "yaw_rad")


def errors(data, predicted):
    if predicted.shape != (len(data.row), STEPS, 3) or not np.isfinite(predicted).all():
        raise ValueError("trajectory shape or missing forecast")
    return endpoint_errors(data, predicted[:, -1])


def endpoint_errors(data, final):
    if (
        final.shape != data.target.shape
        or not np.isfinite(final).all()
        or not np.isfinite(data.target).all()
    ):
        raise ValueError("endpoint shape or missing forecast")
    delta = final - data.target
    return np.column_stack([np.hypot(delta[:, 0], delta[:, 1]), abs(wrap(delta[:, 2]))])


def summary(err):
    if err.ndim != 2 or err.shape[1] != 2 or not err.size or not np.isfinite(err).all():
        raise ValueError("incomplete error matrix")
    results = {}
    for i, key in enumerate(NAMES):
        x = err[:, i]
        p50, p95 = np.quantile(x, [0.5, 0.95])
        results[key] = dict(
            mean=float(x.mean()),
            median=float(p50),
            p95=float(p95),
            maximum=float(x.max()),
        )
    return dict(windows=len(err), **results)


def macro(table):
    """Weight each recording equally, regardless of its number of maneuvers."""
    if not table:
        raise ValueError("no conditions")
    return dict(
        zip(
            NAMES,
            map(float, np.mean([e.mean(axis=0) for e in table.values()], axis=0)),
            strict=True,
        )
    )


def paired(reference, candidate, *, seed=523, samples=5000, block=5):
    """Circular moving blocks of consecutive complete maneuvers within a recording.

    All rows stay paired across methods and inside their original maneuvers.
    Negative values favor the candidate. Quantiles are conditional on the
    recorded sites and platforms. They are not population confidence bounds.
    """
    if (
        not reference
        or reference.keys() != candidate.keys()
        or samples < 1
        or block < 1
    ):
        raise ValueError("unmatched recordings or invalid resampling")
    rng = np.random.default_rng(seed)
    draws = np.zeros((samples, 2))
    diffs = {}
    for k in sorted(reference):
        a, b = reference[k], candidate[k]
        if (
            a.shape != b.shape
            or a.ndim != 2
            or a.shape[1] != 2
            or len(a) % 3
            or len(a) < 3 * block
            or not np.isfinite(a).all()
            or not np.isfinite(b).all()
        ):
            raise ValueError("unmatched maneuver blocks")
        delta = (b - a).reshape(-1, 3, 2).mean(1)
        diffs[k] = delta
        n = len(delta)
        starts = rng.integers(n, size=(samples, (n + block - 1) // block, 1))
        index = ((starts + np.arange(block)) % n).reshape(samples, -1)[:, :n]
        draws += delta[index].mean(1) / len(reference)
    return dict(
        samples=samples,
        block_maneuvers=block,
        seed=seed,
        candidate_minus_reference=macro(diffs),
        percentile_95={
            k: list(map(float, np.quantile(draws[:, i], [0.025, 0.975])))
            for i, k in enumerate(NAMES)
        },
    )
