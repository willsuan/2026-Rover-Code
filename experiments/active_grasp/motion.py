"""Check agreement over disjoint bursts at identical calibrated camera rays."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from . import rays as K


METHODS = ("point", "local", "joint", "learned")
EARLY = slice(0, 5)
LATE = slice(5, 9)


@dataclass(frozen=True)
class Agreement:
    score: float
    overlap: int
    foreground: int


def disagreement(first, last):
    """Normalized support change on directly measured rays, per camera."""
    valid = np.isfinite(first) & np.isfinite(last)
    n = int(valid.sum())
    if n < 0.45 * valid.size:
        return Agreement(1.0, n, 0)
    a, b = [np.clip((v[valid] - 0.010) / 0.014, 0.0, 1.0) for v in (first, last)]
    joint = int(np.count_nonzero((a > 0.65) & (b > 0.65)))
    if joint < 240 or max(a.sum(), b.sum()) > 0.20 * n:
        return Agreement(1.0, n, joint)
    score = ((a - b) ** 2).sum() / ((a * a + b * b).sum())
    return Agreement(float(score), n, joint)


def calculate(pair, rgb, z, model, methods=METHODS):
    if (
        tuple(v.index for v in pair) != (0, 1)
        or rgb.shape != (2, 9, *K.SHAPE, 3)
        or z.shape != rgb.shape[:-1]
    ):
        raise ValueError("movement comparison requires paired nine-frame capture")
    by_method = {k: [] for k in methods}
    for v in pair:
        maps = {k: [] for k in methods}
        for window in (EARLY, LATE):
            q = K.observe(z[v.index, window], v.image.focal, v.rig)
            f = K.features(q, rgb[v.index, window])
            for k in methods:
                maps[k].append(q.height(f.estimate(k, model)))
        for k in methods:
            by_method[k].append(disagreement(*maps[k]))
    return {k: tuple(records) for k, records in by_method.items()}


def scores(readings):
    return {k: max(a.score for a in ab) for k, ab in readings.items()}
