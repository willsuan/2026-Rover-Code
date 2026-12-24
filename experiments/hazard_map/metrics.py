"""Geometry, missed components and uncertainty at the level of independent scenes."""

from __future__ import annotations

import cv2
import numpy as np
from terrain_forecast import preview as grid
from . import analytic, features as f, predict as p


def count(mask):
    return mask.sum(axis=(1, 2))


def ratio(a, b):
    return dict(numerator=int(a), denominator=int(b), value=float(a / b) if b else None)


def components(truth, raised):
    positives = missed = 0
    for y, z in zip(truth, raised, strict=True):
        n, ids = cv2.connectedComponents(y.astype("u1"), connectivity=8)
        seen = np.bincount(ids[z], minlength=n)[1:]
        positives += n - 1
        missed += int(np.sum(seen == 0))
    return ratio(missed, positives)


def score(truth, observation, raised, height):
    if (
        truth.ndim != 3
        or truth.shape[1:] != f.PLAN
        or truth.dtype != np.float32
        or not np.isfinite(truth).all()
        or truth.min() < 0
        or truth.max() > 0.17
        or observation.shape != truth.shape
        or observation.dtype != np.bool_
        or raised.shape != truth.shape
        or raised.dtype != np.bool_
        or height.shape != truth.shape
        or not np.isfinite(height).all()
        or height.min() < 0
        or height.max() > 0.201
    ):
        raise ValueError("terrain comparison dimensions or values")
    y = truth >= p.LIMIT
    overlap = raised & y
    tp = count(overlap)
    union = count(raised | y)
    observed = count(y)
    prediction = count(raised)
    no_event = observed == 0
    flat = truth.max((1, 2)) == 0
    boundary = y & (analytic.neighborhood(y) < 9)
    far = (grid.X_MIN + grid.RES * (np.arange(grid.COLS) + 0.5) >= 2.0) & y
    error = abs(truth.astype(float) - height)

    def recall(mask):
        return ratio((overlap & mask).sum(), mask.sum())

    report = dict(
        iou=ratio(tp.sum(), union.sum()),
        recall=recall(y),
        precision=ratio(tp.sum(), prediction.sum()),
        recall_edge=recall(boundary),
        recall_far=recall(far),
        recall_sparse=recall(~observation & y),
        missed_components=components(y, raised),
        entirely_missed=ratio(((tp == 0) & ~no_event).sum(), (~no_event).sum()),
        false_flat=ratio(((prediction > 0) & flat).sum(), flat.sum()),
        false_no_event=ratio(((prediction > 0) & no_event).sum(), no_event.sum()),
        height_mae_m=float(error.mean()),
        positive_mae_m=float(error[y].mean()) if y.any() else None,
    )
    rows = np.stack(
        (
            tp,
            union,
            observed,
            prediction,
            (tp == 0) & ~no_event,
            (prediction > 0) & flat,
            flat,
            count(overlap & boundary),
            count(boundary),
            count(overlap & far),
            count(far),
        ),
        axis=1,
    )
    return report, rows


def paired(rows, samples=4000):
    # Each count is aggregated before division. Never resample individual pixels.
    rng = np.random.default_rng(459613)
    n = len(rows["context"])
    if not n or any(x.shape != (n, 11) for x in rows.values()):
        raise ValueError("scene rows")
    use = ("context", "tuned", "local", "fused", "single")
    z = np.concatenate([rows[k] for k in use], axis=1).astype(float)
    total = np.empty((samples + 1, z.shape[1]))
    total[0] = z.sum(0)
    for i in range(1, samples + 1, 128):
        k = min(128, samples + 1 - i)
        indices = rng.integers(n, size=(k, n))
        counts = np.bincount(
            (indices + n * np.arange(k)[:, None]).ravel(), minlength=n * k
        )
        total[i : i + k] = counts.reshape(k, n) @ z
    t = total.reshape(samples + 1, len(use), -1)
    out = {}
    for name, a, b in (
        ("iou", 0, 1),
        ("recall", 0, 2),
        ("precision", 0, 3),
        ("flat_alarm", 5, 6),
        ("edge", 7, 8),
        ("far", 9, 10),
    ):
        metric = np.divide(
            t[:, :, a],
            t[:, :, b],
            out=np.full(t.shape[:2], np.nan),
            where=t[:, :, b] > 0,
        )
        for j, ref in enumerate(use[1:], 1):
            diff = metric[:, 0] - metric[:, j]
            # Do not silently discard resamples with an undefined denominator.
            interval = (
                np.quantile(diff[1:], [0.025, 0.975]).tolist()
                if np.isfinite(diff[1:]).all()
                else None
            )
            out[f"context_vs_{ref}.{name}"] = dict(
                value=float(diff[0]) if np.isfinite(diff[0]) else None,
                interval95=interval,
            )
    return out
