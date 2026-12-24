"""Synthetic calibration for an entire group of paired appearances."""

from __future__ import annotations
import numpy as np
from ground_motion.evaluate import threshold
from visual_motion.evaluate import stats
from . import render, predict as P


def validate(y):
    if (
        y.ndim != 3
        or min(y.shape) < 1
        or y.shape[2] != 4
        or (y < 0).any()
        or not np.isfinite(y).all()
        or (y[..., P.SCALE] <= 0).any()
    ):
        raise ValueError("invalid drive errors or scales")


def fit(paired):
    validate(paired)
    if len(paired) != len(render.VIEWS) or paired.shape[1] % 2:
        raise ValueError(
            "one full set of matched appearances and balanced calibration groups required"
        )
    ratio = paired[..., P.END] / paired[..., P.SCALE]
    worst = ratio.max(axis=0)
    groups = {
        k: threshold(x) for k, x in zip(render.S.SETS, np.split(worst, 2), strict=True)
    }
    attainable = all(v["cut"] is not None for v in groups.values())
    return dict(
        fixed=threshold(paired[..., P.END].ravel()),
        pooled=threshold(ratio.ravel()),
        groups=groups,
        worst=max(v["cut"] for v in groups.values()) if attainable else None,
    )


def width(cuts, scales):
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("invalid estimated scale")
    fixed = cuts["fixed"]["cut"]
    pooled = cuts["pooled"]["cut"]
    worst = cuts["worst"]
    return dict(
        fixed=None if fixed is None else np.full_like(scales, fixed, dtype=float),
        pooled=None if pooled is None else scales * pooled,
        worst=None if worst is None else scales * worst,
    )


def check(cuts, paired):
    validate(paired)
    error = paired[..., P.END]
    scales = paired[..., P.SCALE]

    def evaluate(r):
        if r is None:
            return None
        ok = error <= r
        return dict(
            total=error.size,
            covered=int(ok.sum()),
            drives=error.shape[1],
            all_covered=int(ok.all(0).sum()),
            misses80=int(((r <= 0.08) & (error > 0.08)).sum()),
            narrow=int((r <= 0.08).sum()),
            radius=stats(r.ravel()),
        )

    return {k: evaluate(r) for k, r in width(cuts, scales).items()}
