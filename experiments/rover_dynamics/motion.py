"""Exact planar transforms and local two-wheel summaries, with continuous yaw."""

from __future__ import annotations

import numpy as np

from .observations import DT, RADIUS, TRACK


def body_increments(path):
    """Map relative pose samples to piecewise-constant body twist by log(SE2)."""
    if (
        path.ndim != 3
        or path.shape[2] != 3
        or path.shape[1] < 1
        or path.dtype.kind != "f"
        or not np.isfinite(path).all()
    ):
        raise ValueError("local path")
    p = path.astype(float, copy=False)
    dx, dy, theta = np.moveaxis(
        np.diff(p, axis=1, prepend=np.zeros_like(p[:, :1])), -1, 0
    )
    if np.max(abs(theta)) >= np.pi:
        raise ValueError("unresolved heading increment")
    mid = p[:, :, 2] - theta * 0.5
    stretch = DT * np.sinc(theta / (2 * np.pi))
    c, s = np.cos(mid) / stretch, np.sin(mid) / stretch
    return np.stack((dx * c + dy * s, dy * c - dx * s, theta / DT), axis=-1)


def integrate(twist):
    """Body twist at each interval, pose at each interval end."""
    vx, vy, w = np.moveaxis(twist.astype(float, copy=False), -1, 0)
    angle = DT * w
    yaw = np.cumsum(angle, axis=1)
    gain = DT * np.sinc(angle / (2 * np.pi))
    c, s = np.cos(yaw - angle * 0.5) * gain, np.sin(yaw - angle * 0.5) * gain
    return np.stack(
        (np.cumsum(vx * c - vy * s, axis=1), np.cumsum(vx * s + vy * c, axis=1), yaw),
        axis=-1,
    )


def sides(rates):
    """Median within each side in nominal tangential units [m/s]."""
    if rates.shape[-1] != 6:
        raise ValueError("six encoders")
    return np.median(rates.reshape(*rates.shape[:-1], 2, 3), axis=-1) * RADIUS


def nominal(query):
    """No slip or response lag. No learned calibration."""
    query.validate()
    left, right = np.moveaxis(query.plan.astype(float), -1, 0)
    return integrate(
        np.stack(
            ((left + right) * 0.5, np.zeros_like(left), (right - left) / TRACK), axis=-1
        )
    )
