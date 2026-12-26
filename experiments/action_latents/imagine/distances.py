"""One row of error and calibration diagnostics per independent start."""

from __future__ import annotations
import numpy as np
import torch

from . import views

DRAWS = 8
# Shift by three requests. No branch maps to itself.
SHIFT = 3
BOOT = 4000
STATS = (
    "energy",
    "other_energy",
    "distance",
    "half_spread",
    "mae",
    "rms",
    "coarse",
    "retrieval",
    "spatial",
    "temporal",
    "mean_color_error",
    "mean_color_width",
    "inside",
    "inside_or_equal",
    "t05",
    "t10",
    "t15",
    "t20",
)


def validate(prediction, target):
    if (
        prediction.ndim != 7
        or prediction.shape[0] not in (1, DRAWS)
        or prediction.shape[1:] != target.shape
        or target.shape[1:] != (7, 4, 15, 24, 3)
        or not prediction.is_floating_point()
        or not len(target)
    ):
        raise ValueError("series dimensions")
    for x in (prediction, target):
        if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 255:
            raise ValueError("expected RGB in [0, 255]")


def distance(estimate, truth):
    return (estimate - truth).square().flatten(3).mean(-1).sqrt().mean(0)


def spread(estimate):
    # U-statistic. Exclude identical draw indices and include both orders.
    n, b = estimate.shape[:2]
    if n == 1:
        return estimate.new_zeros((b, 7))
    block = estimate.flatten(3).permute(1, 2, 0, 3).contiguous()
    # cdist batches the same comparison over distinct starts and commands.
    matrix = torch.cdist(block, block, compute_mode="donot_use_mm_for_euclid_dist")
    return matrix.sum((-1, -2)) / (2 * n * (n - 1) * block.shape[-1] ** 0.5)


def retrieve(mean, truth):
    """Fractional tie credit. Seven identical estimates can never score 100%."""
    m = mean.flatten(2)
    t = truth.flatten(2)
    x = torch.cdist(t, m, compute_mode="donot_use_mm_for_euclid_dist")
    best = x == x.amin(-1, keepdim=True)
    return (best.diagonal(dim1=1, dim2=2) / best.sum(-1)).mean(1)


def variogram(x, y, axis):
    delta = x.diff(dim=axis).abs().mean(0) - y.diff(dim=axis).abs()
    return delta.square().flatten(1).mean(-1)


def block_error(x, y):
    return (
        views.tiles(x - y)
        .unflatten(-1, (4, 3, 3, 3))
        .mean((-3, -2))
        .square()
        .flatten(2)
        .mean(-1)
        .sqrt()
        .mean(1)
    )


def scores(x, target):
    validate(x, target)
    y = target.to(x)
    n = len(y)
    d = distance(x, y)
    other = distance(x, y.roll(-SHIFT, 1))
    adjustment = spread(x)
    avg = x.mean(0)
    error = avg - y
    low = x.mean((-3, -2, -1))
    actual = y.mean((-3, -2, -1))
    a = low.amin(0)
    b = low.amax(0)

    def mean(v):
        return v.float().flatten(1).mean(-1)

    columns = [
        (d - adjustment).mean(1),
        (other - adjustment).mean(1),
        d.mean(1),
        adjustment.mean(1),
        mean(error.abs()),
        error.square().flatten(2).mean(-1).sqrt().mean(1),
        block_error(avg, y),
        retrieve(avg, y),
        ((variogram(x, y, -2) + variogram(x, y, -3)) / 2).sqrt(),
        variogram(x, y, -4).sqrt(),
        mean((low.mean(0) - actual).abs()),
        mean(b - a),
        mean((a < actual) & (actual < b)),
        mean((a <= actual) & (actual <= b)),
    ]
    columns.extend(error.square().flatten(3).mean(-1).sqrt().mean(1).unbind(1))
    result = torch.stack(columns, dim=-1)
    if not torch.isfinite(result).all() or result.shape != (n, len(STATS)):
        raise ValueError("incomplete diagnostics")
    return result.cpu().numpy()


def improve(before, after, *, seed=493601):
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    if (
        before.ndim != 1
        or before.shape != after.shape
        or len(before) < 2
        or not np.isfinite([before, after]).all()
    ):
        raise ValueError("expected one pair per complete history")
    delta = before - after
    rng = np.random.default_rng(seed)
    blocks = []
    for i in range(0, BOOT, 100):
        ids = rng.integers(len(delta), size=(min(BOOT - i, 100), len(delta)))
        blocks.append(delta[ids].mean(1))
    lo, hi = np.quantile(np.concatenate(blocks), (0.025, 0.975))
    return dict(
        n=len(delta),
        mean=float(delta.mean()),
        low=float(lo),
        high=float(hi),
        better=int(np.sum(delta > 0)),
        worse=int(np.sum(delta < 0)),
    )


def describe(rows, baseline, flow):
    if flow == baseline or flow not in rows or baseline not in rows:
        raise ValueError("missing frozen comparison")
    table = {}
    n = len(rows[flow])
    for key, a in rows.items():
        if a.shape != (n, len(STATS)) or not np.isfinite(a).all():
            raise ValueError("invalid score panel")
        table[key] = dict(zip(STATS, map(float, a.mean(0, dtype=float)), strict=True))
        table[key]["p95_energy"] = float(np.quantile(a[:, 0], 0.95))
    x = rows[flow][:, 0]
    simple = improve(rows[baseline][:, 0], x)
    wrong = improve(rows[flow][:, 1], x)
    return dict(
        n=n,
        methods=table,
        flow=flow,
        comparator=baseline,
        vs_other=wrong,
        vs_simple=simple,
        passes=wrong["low"] > 0 and simple["low"] > 0,
    )
