"""Summarize the response evidence before looking at any proposed motion."""

from __future__ import annotations

import numpy as np

from rover_dynamics.motion import sides
from rover_dynamics.observations import RADIUS, History
from response_study import estimate

POSTERIOR = (
    "delay",
    "delay_sd",
    "time_constant",
    "time_sd",
    "gain",
    "gain_sd",
    "residual",
)
SERIES = (
    "demand",
    "steer",
    "advance",
    "yaw",
    "tangent",
    "difference",
    "drift",
    "residual",
)
NAMES = (
    tuple(name + "_" + k for k in ("mean", "spread") for name in POSTERIOR)
    + (
        "turn_gain",
        "turn_innovation",
        "missed_yaw",
        "steer_response",
        "straight_response",
        "yaw_offset",
        "low_effort",
        "at_limit",
        "wheel_dispersion",
        "wheel_peak",
        "step_count",
        "first_input",
        "recent_input",
        "last_steer",
        "last_forward",
        "last_gyro",
    )
    + tuple(name + "_" + k for name in SERIES for k in ("rms", "delta", "active"))
)
WIDTH = len(NAMES)


def rms(x):
    return np.sqrt(np.mean(x * x, axis=1))


def slope(x, y):
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    return np.sum(x * y, axis=1) / (0.02 + np.sum(x * x, axis=1))


def describe(h: History, fit=None):
    """All columns are unchanged by reflecting the physical problem."""
    h.validate()
    if fit is None:
        fit = estimate.condition(h)
    u = h.actions.astype(float)
    e = h.encoder.astype(float)
    r = sides(e)
    y = h.gyro.astype(float)
    v = u.mean(2)
    a = r.mean(2)
    w = u[:, :, 1] - u[:, :, 0]
    d = r[:, :, 1] - r[:, :, 0]
    residual = y - fit.turn * d
    spread = np.ptp(e.reshape(len(u), 20, 2, 3), axis=3) * RADIUS
    effort = np.max(abs(u), axis=2)
    # A centered slope distinguishes an offset on a stationary gyro from
    # an attenuated turn. Never divide by the instantaneous wheel rate.
    columns = [
        fit.turn[:, 0],
        slope(d, y),
        rms(y - 0.63 * d),
        slope(w, d),
        slope(v, a),
        abs(residual.mean(1)),
        (effort < 0.04).mean(1),
        (effort >= 0.94).mean(1),
        spread.mean((1, 2)),
        spread.max((1, 2)),
        (np.max(abs(np.diff(u, axis=1)), axis=2) > 0.045).mean(1),
        effort[:, :4].mean(1),
        effort[:, -4:].mean(1),
        abs(w[:, -1]),
        abs(v[:, -1]),
        abs(y[:, -1]),
    ]
    for s in (v, w, a, y, d, w - d, v - a, residual):
        columns.extend([rms(s), rms(np.diff(s, axis=1)), rms(s[:, -5:])])
    result = np.column_stack(
        (fit.stats.mean(axis=1), np.ptp(fit.stats, axis=1), *columns)
    ).astype("f4")
    if result.shape != (len(u), WIDTH) or not np.isfinite(result).all():
        raise ValueError("history evidence")
    return result


def standardize(x, mean, scale):
    if (
        x.ndim != 2
        or x.shape[1] != WIDTH
        or mean.shape != (WIDTH,)
        or scale.shape != (WIDTH,)
        or not np.isfinite(x).all()
        or not np.isfinite(mean).all()
        or not np.isfinite(scale).all()
        or np.min(scale) <= 0
    ):
        raise ValueError("invalid response statistics")
    return ((x - mean) / scale).clip(-5.0, 5.0).astype("f4")
