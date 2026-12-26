"""Estimate a known tool's pose from the receiving cameras, before reading a goal."""

from __future__ import annotations

from dataclasses import asdict
from math import pi, radians, remainder

import numpy as np
from grip_depth import pair_review

from . import pose, refine

METHODS = ("top", "raster", "edge", "single", "paired")
MAX_SPREAD_MM = 3.5
MAX_YAW = radians(3.0)
WINDOW = 5


def validate(cameras, depth):
    if (
        len(cameras) != 2
        or depth.shape != (2, WINDOW, 160, 160)
        or depth.dtype != np.float32
    ):
        raise ValueError("expected a pair of five calibrated exposures each")
    a, b = map(pair_review.geometry, cameras)
    centers = [-q.rotation.T @ q.translation for q in (a[3], b[3])]
    if a[0] == b[0] or a[1] == b[1] or np.linalg.norm(np.subtract(*centers)) < 0.05:
        raise ValueError("independent receiving cameras required")
    # All-NaN views explicitly represent a missing camera. Repeating them gives
    # no information. Reusing any other exposure is not a synchronized burst.
    seen = set()
    for frame in depth.reshape(-1, 160, 160):
        if np.isnan(frame).all():
            continue
        key = np.nan_to_num(frame, nan=0.0).tobytes()
        if key in seen:
            raise ValueError("repeated depth exposure")
        seen.add(key)


def reject(fit):
    if fit is None:
        return "no_signal"
    if fit.edge:
        return "search_limit"
    if fit.score < 0.12 or fit.gap < 0.006:
        return "ambiguous"
    if min(fit.handle, fit.surround) < 0.22:
        return "occluded"
    if fit.foreground < 0.45 or fit.background < 0.4:
        return "weak_contrast"
    return None


def solve(grid, fine=True):
    peak = pose.solve(grid)
    reason = reject(peak)
    edge = refine.fit(grid, peak) if fine and reason is None else None
    if fine and edge is None and reason is None:
        reason = "edge_fit"
    return dict(
        raster=asdict(peak) if peak is not None else None,
        edge=asdict(edge) if edge is not None else None,
        reason=reason,
    )


def compare(pair, left, right):
    """The two eye estimates start from independent searches."""
    if pair["edge"] is None:
        return None, None, pair["reason"], None
    if left["edge"] is None or right["edge"] is None:
        return None, None, "missing_eye_support", None
    a, b = left["edge"], right["edge"]
    spread = float(np.linalg.norm(np.subtract(a["xy_mm"], b["xy_mm"])))
    yaw = abs(remainder(a["yaw_rad"] - b["yaw_rad"], 2 * pi))
    if spread > MAX_SPREAD_MM or yaw > MAX_YAW:
        return spread, yaw, "disagreement", None
    scale_mm = (
        0.1
        + 0.55 * pair["edge"]["scale"]
        + 0.25 * spread
        + 0.02 / (pair["raster"]["gap"] + 0.025)
    )
    return spread, yaw, "available", scale_mm


def measure(cameras, depth, *, ablations=False):
    """No marker, jaw data, proposal or simulator input is accepted."""
    validate(cameras, depth)
    left, right, pair = map(solve, pose.maps(cameras, depth))
    spread, yaw, status, scale = compare(pair, left, right)
    calibrated = pair["edge"] if status == "available" else None
    output = dict(
        status=status,
        spread_mm=spread,
        spread_yaw_rad=yaw,
        scale_mm=scale,
        estimates=dict(paired=calibrated),
        observations=dict(first=left, second=right, pair=pair),
    )
    if ablations:
        top = solve(pose.maps(cameras, depth, 32.0)[2], fine=False)
        output["observations"]["top"] = top
        output["estimates"].update(
            top=top["raster"] if top["reason"] is None else None,
            raster=pair["raster"] if pair["reason"] in (None, "edge_fit") else None,
            edge=pair["edge"],
            single=left["edge"],
        )
    return output


def jaws(closed, slides_m):
    """Simple gripper-only control. Both slides first closed, then stayed open."""
    if type(closed) is not bool:
        raise ValueError("invalid closure flag")
    values = np.asarray(slides_m)
    if (
        values.shape != (WINDOW, 2)
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
        or np.any(abs(values) > 0.05)
    ):
        raise ValueError("invalid slide displacement in metres")
    return bool(closed and abs(values).max() < 0.001)


def marker(point):
    xy = np.asarray(point)
    if (
        xy.shape != (2,)
        or xy.dtype.kind not in "iuf"
        or not np.isfinite(xy).all()
        or np.linalg.norm(xy) > 12.000001
    ):
        raise ValueError("marker outside the receiving disk")
    return xy.astype(float)


def distance(estimate, point):
    return float(np.linalg.norm(np.subtract(estimate["xy_mm"], marker(point))))


def classify(estimate, point, radius_mm):
    point = marker(point)
    if estimate is None or radius_mm is None:
        return "unavailable"
    if not np.isfinite(radius_mm) or radius_mm < 0:
        raise ValueError("invalid localization margin")
    d = distance(estimate, point)
    if d + radius_mm <= 5.0:
        return "confirmed"
    if d - radius_mm > 5.0:
        return "outside"
    return "ambiguous"
