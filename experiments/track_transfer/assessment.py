"""Paired metrics, predictive uncertainty and a decision that never retunes on gravel."""

from __future__ import annotations

import numpy as np
from . import recordings as rec


FIELDS = ("endpoint_m", "angle_rad", "path_m", "early_m", "middle_m", "late_m")
REPEATS = 4000


def errors(poses, truth):
    n = len(poses)
    for x in (poses, truth):
        rec.measure(x, (n, rec.STEPS, 3))
    xy = np.linalg.norm(poses[:, :, :2] - truth[:, :, :2], axis=-1)
    yaw = abs(rec.wrap(poses[:, -1, 2] - truth[:, -1, 2]))
    return np.column_stack((xy[:, -1], yaw, xy.mean(axis=1), xy[:, [4, 9, 14]]))


def groups(route, values):
    if (
        route.ndim != 1
        or route.dtype.kind not in "ui"
        or values.shape != route.shape
        or not len(values)
        or not np.isfinite(values).all()
    ):
        raise ValueError("one finite sample per window")
    _, ix = np.unique(route, return_inverse=True)
    n = np.bincount(ix)
    total = np.bincount(ix, weights=values)
    return n, total


def stats(x, route):
    if len(x) == 0:
        return None
    if x.shape != (len(route), len(FIELDS)) or not np.isfinite(x).all():
        raise ValueError("incomplete residuals")
    n, total = groups(route, x[:, 0])
    return dict(
        n=len(x),
        files=len(n),
        mean=dict(zip(FIELDS, map(float, x.mean(0)), strict=True)),
        route_weighted_m=float((total / n).mean()),
        median_m=float(np.median(x[:, 0])),
        p95_m=float(np.percentile(x[:, 0], 95)),
        p95_angle_rad=float(np.percentile(x[:, 1], 95)),
        peak_m=float(x[:, 0].max()),
    )


def compare(before, after, route):
    if not len(route):
        return None
    if (
        not (before.shape == after.shape == route.shape)
        or not np.isfinite([before, after]).all()
    ):
        raise ValueError("matched endpoints required")
    d = before - after
    n, total = groups(route, d)
    interval = None
    if len(n) > 1:
        draws = np.random.default_rng(871503).integers(len(n), size=(REPEATS, len(n)))
        gain = total[draws].sum(1) / n[draws].sum(1)
        low, high = np.percentile(gain, [2.5, 97.5])
        interval = [float(low), float(high)]
    return dict(
        n=len(route),
        files=len(n),
        gain_m=float(d.mean()),
        file_gain_m=float((total / n).mean()),
        interval_m=interval,
        wins=int(np.sum(d > 0)),
        losses=int(np.sum(d < 0)),
        wins_by_file=int(np.sum(total > 0)),
    )


def measurements(errors, route, masks):
    return {group: stats(errors[mask], route[mask]) for group, mask in masks.items()}


def paired(reference, test, route, masks):
    return {
        k: compare(reference[mask, 0], test[mask, 0], route[mask])
        for k, mask in masks.items()
    }


def scale(sigma):
    if sigma.ndim != 1 or not np.isfinite(sigma).all() or (sigma < 0).any():
        raise ValueError("seed disagreement")
    # Keep 2 cm of irreducible positional noise even under unanimous prediction.
    return np.hypot(sigma, 0.02)


def development_band(error, spread):
    if error.shape != spread.shape or not len(error):
        raise ValueError("matched calibration")
    return dict(
        fixed_m=float(np.quantile(error, 0.90, method="higher")),
        multiplier=float(np.quantile(error / scale(spread), 0.90, method="higher")),
    )


def coverage(error, spread, band):
    if error.shape != spread.shape or not len(error):
        raise ValueError("unmatched uncertainty")
    radius = band["multiplier"] * scale(spread)
    i = np.argsort(spread, kind="stable")
    cut = max(1, len(i) // 5)
    return dict(
        fixed_coverage=float((error <= band["fixed_m"]).mean()),
        scaled_coverage=float((error <= radius).mean()),
        mean_radius_m=float(radius.mean()),
        mean_spread_m=float(spread.mean()),
        lowest_m=float(error[i[:cut]].mean()),
        highest_m=float(error[i[-cut:]].mean()),
    )


def select(summary, names):
    if not names:
        raise ValueError("no alternatives")
    return min(names, key=lambda k: (summary[k]["all"]["mean"]["endpoint_m"], k))


def decision(learned, reference, gravel, grass):
    """Primary test, same pair on both sites. Heading is a separate diagnostic."""
    a = gravel["comparisons"]["chosen"]["all"]
    b = gravel["results"]
    c = grass["results"]
    if any(x["chosen"] != [reference, learned] for x in (gravel, grass)):
        raise ValueError("changed selection")
    checks = dict(
        positive_gain=a["interval_m"] is not None and a["interval_m"][0] > 0,
        gravel_tail=b[learned]["all"]["p95_m"] <= 1.05 * b[reference]["all"]["p95_m"],
        grass_mean=c[learned]["all"]["mean"]["endpoint_m"]
        <= 1.05 * c[reference]["all"]["mean"]["endpoint_m"],
    )
    return dict(checks=checks, advance=all(checks.values()), hardware_approval=False)
