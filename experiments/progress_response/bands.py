"""Calibration and paired error summaries with whole drives as sampling units."""

from __future__ import annotations
import numpy as np

SAMPLES = 4000
RADIUS = 0.080


def matrix(errors, scale):
    # drive, presentation, origin, elapsed step
    if (
        errors.ndim != 4
        or errors.shape != scale.shape
        or min(errors.shape) < 1
        or np.any(errors < 0.0)
        or not np.isfinite(errors).all()
        or np.any(scale <= 0.0)
        or not np.isfinite(scale).all()
    ):
        raise ValueError("invalid path intervals")


def order_statistic(values):
    a = np.asarray(values)
    if a.ndim != 1 or not np.isfinite(a).all() or np.any(a < 0.0):
        raise ValueError("invalid calibration")
    rank = (19 * (len(a) + 1) + 19) // 20
    if rank > len(a):
        return None
    return float(np.partition(a, rank - 1)[rank - 1])


def constant(errors):
    return np.broadcast_to(
        np.arange(1, errors.shape[-1] + 1, dtype=float) * 0.1, errors.shape
    )


def cutoff(groups):
    if len(groups) != 2:
        raise ValueError("need both calibration groups")
    values = []
    for errors, scale in groups:
        matrix(errors, scale)
        values.append(order_statistic((errors / scale).max((1, 2, 3))))
    if None in values:
        return None
    return max(values)


def coverage(errors, scale, k):
    matrix(errors, scale)
    if k is None:
        return None
    if type(k) is not float or not np.isfinite(k) or k < 0:
        raise ValueError("invalid coverage factor")
    radius = scale.astype(float) * k
    ok = errors <= radius + 1e-12
    all_ok = ok.all((1, 2, 3))
    prefix = np.logical_and.accumulate(radius <= RADIUS, axis=-1)
    used = prefix.sum(-1)
    return dict(
        covered=int(all_ok.sum()),
        drives=len(errors),
        simultaneous=float(all_ok.mean()),
        individual=float(ok.mean()),
        mean_prefix_ms=float(100 * used.mean()),
        no_prefix=int((used == 0).sum()),
        queries=used.size,
        over_radius_in_prefix=int(((errors > RADIUS) & prefix).any(-1).sum()),
        by_step={
            str(t): dict(
                mean_m=float(radius[..., t - 1].mean()),
                median_m=float(np.median(radius[..., t - 1])),
                p95_m=float(np.quantile(radius[..., t - 1], 0.95)),
                covered=float(ok[..., t - 1].mean()),
            )
            for t in (1, 5, 10, 20)
            if t <= errors.shape[-1]
        },
    )


def drives(a):
    if a.ndim != 4 or not np.isfinite(a).all() or min(a.shape) < 1 or np.any(a < 0):
        raise ValueError("invalid errors")
    return a[..., -1].mean((1, 2))


def comparison(a, b):
    if a.shape != b.shape:
        raise ValueError("unpaired drives")
    change = drives(a) - drives(b)
    rng = np.random.default_rng(44491)
    draws = np.concatenate(
        [
            change[rng.integers(len(change), size=(100, len(change)))].mean(1)
            for _ in range(SAMPLES // 100)
        ]
    )
    return dict(
        mean_m=float(change.mean()),
        interval95_m=np.quantile(draws, [0.025, 0.975]).tolist(),
        lower=int((change < 0).sum()),
        higher=int((change > 0).sum()),
        worse_80mm=int((change > 0.08).sum()),
        better_80mm=int((change < -0.08).sum()),
    )


def summary(errors):
    unit = drives(errors)
    last = errors[..., -1]
    return dict(
        n=len(errors),
        mean_m=float(unit.mean()),
        p95_m=float(np.quantile(unit, 0.95)),
        maximum_m=float(unit.max()),
        worst_query_m=float(last.max()),
        over_250mm=int((last > 0.250).sum()),
        queries=last.size,
        by_step_m={str(t): float(errors[..., t - 1].mean()) for t in (1, 5, 10, 20)},
    )
