"""Local, mirror-invariant measurements of lag, steering and available progress."""

from __future__ import annotations
import numpy as np

from .evidence import Inputs, INTERVAL_MS

NAMES = (
    "clock",
    "range",
    "position",
    "along",
    "cross",
    "angular",
    "needed",
    "limit",
    "speed",
    "steer",
    "along_rate",
    "cross_rate",
    "yaw_rate",
    "reference_rate",
    "goal_rate",
    "slip",
    "turn_error",
    "same_direction",
    "miss_600",
    "range_600",
    "saturation_600",
    "slip_600",
    "speed_600",
    "demand_600",
    "miss_1200",
    "slip_1200",
)
WIDTH = len(NAMES)
BASELINES = ("position", "slip", "reach", "brake")
DT = INTERVAL_MS / 1000.0


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def before(z, n=1):
    return z[:, np.maximum(np.arange(z.shape[1]) - n, 0)]


def average(x, n):
    y = np.cumsum(x, axis=1)
    ids = np.arange(y.shape[1])
    return (y - np.where(ids >= n, before(y, n), 0.0)) / np.minimum(n, ids + 1)


def along(delta, angle):
    return delta[:, :, 0] * np.cos(angle) + delta[:, :, 1] * np.sin(angle)


def length(x):
    return np.hypot(x[:, :, 0], x[:, :, 1])


def describe(data: Inputs):
    data.check()
    m, r, u = data.measured, data.target, data.requests
    dist = length(data.goal[:, None] - m)
    gap = r - m
    err = length(gap)
    elapsed = np.broadcast_to(np.arange(m.shape[1]) * DT, err.shape)
    request = u.mean(2)
    demand = request.mean(2)
    turn = request[:, :, 1] - request[:, :, 0]
    high = np.max(abs(u), axis=(2, 3))
    step = (m - before(m)) / DT
    heading = before(m[:, :, 2])
    forward = along(step, heading)
    cross = along(step, heading + np.pi / 2)
    yaw = wrap(m[:, :, 2] - heading) / DT
    drift = (before(dist) - dist) / DT
    slip = demand - forward
    target_speed = length(r - before(r)) / DT
    remaining = 7.2 - elapsed
    urgency = dist / (remaining + 0.25)
    values = [
        elapsed,
        dist,
        err,
        along(gap, r[:, :, 2]),
        abs(along(gap, r[:, :, 2] + np.pi / 2)),
        abs(wrap(gap[:, :, 2])),
        urgency,
        high,
        demand,
        abs(turn),
        forward,
        abs(cross),
        abs(yaw),
        target_speed,
        drift,
        slip,
        abs(turn * 0.5 - yaw),
        turn * yaw,
        err - before(err, 3),
        average(drift, 3),
        average(high >= 0.94, 3),
        average(slip, 3),
        average(forward, 3),
        average(demand, 3),
        err - before(err, 6),
        average(slip, 6),
    ]
    x = np.stack(values, axis=-1)
    if x.shape[-1] != WIDTH or not np.isfinite(x).all():
        raise ValueError("nonfinite progress features")
    return x.astype("f4")


def baselines(x):
    """All larger scores are worse. Units concern this simulation only."""

    def v(name):
        return x[..., NAMES.index(name)]

    # A simple remaining-distance heuristic including a short response lag.
    # Model a speed change bounded at 1.4 m/s^2 and nominal top speed
    # 0.85 m/s. This is not a physical stopping or feasibility bound.
    remaining = 7.2 - v("clock")
    duration = remaining + 0.20
    speed = np.minimum(v("range_600").clip(0.0, 0.85), 1.4 * duration)
    peak = np.minimum(0.85, (speed + 1.4 * duration) / 2.0)
    loss = ((peak - speed) ** 2 + peak**2) / (2 * 1.4)
    return dict(
        position=v("position"),
        slip=v("slip_1200"),
        reach=v("needed"),
        brake=v("range") - peak * duration + loss,
    )
