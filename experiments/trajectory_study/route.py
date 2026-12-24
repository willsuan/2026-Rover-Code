"""Smooth time-parameterized paths and local-frame observation contracts."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from rover_dynamics.observations import History, DT, FUTURE
from rover_dynamics.scores import wrapped

INTERVALS = 2  # apply two 100 ms control samples before asking again
MOVING = 72
COAST = 10
LENGTH = MOVING + COAST
MAX_SPEED = 0.95


def local(path, origin):
    if (
        path.ndim != 2
        or path.shape[1] != 3
        or origin.shape != (3,)
        or not np.isfinite(path).all()
        or not np.isfinite(origin).all()
    ):
        raise ValueError("trajectory transform")
    x, y, heading = (path - origin).T
    c, s = math.cos(origin[2]), math.sin(origin[2])
    return np.stack((c * x + s * y, c * y - s * x, wrapped(heading)), axis=1)


@dataclass(frozen=True)
class Route:
    """A lateral lane change and an optional bow over a fixed approach distance."""

    length: float
    offset: float
    bow: float

    def __post_init__(self):
        if not (
            2.4 <= self.length <= 3.3
            and abs(self.offset) <= 0.50
            and abs(self.bow) <= 0.25
        ):
            raise ValueError("approach geometry")

    def sample(self, interval):
        """Return reference poses and planar speed/yaw-rate at continuous tick indices."""
        u = np.clip(np.asarray(interval, dtype=float) / MOVING, 0.0, 1.0)
        angle = 2 * np.pi * u
        progress = u - np.sin(angle) / (2 * np.pi)
        dx = self.length * (1 - np.cos(angle)) / (MOVING * DT)
        q = progress * np.pi
        y = 0.5 * self.offset * (1 - np.cos(q)) + self.bow * np.sin(q) ** 2
        k = np.pi / self.length
        slope = k * (0.5 * self.offset * np.sin(q) + self.bow * np.sin(2 * q))
        curve = k * k * (0.5 * self.offset * np.cos(q) + 2 * self.bow * np.cos(2 * q))
        yaw = np.arctan(slope)
        pose = np.stack((progress * self.length, y, yaw), axis=-1)
        speed = dx * np.sqrt(1 + slope * slope)
        yaw_rate = dx * curve / (1 + slope * slope)
        return pose, np.stack((speed, yaw_rate), axis=-1)

    def target(self, at, origin):
        if type(at) is not int or at < 0 or at >= MOVING or at % INTERVALS:
            raise ValueError("decision time")
        ticks = at + np.arange(FUTURE + 1)
        path, _ = self.sample(ticks)
        _, rates = self.sample(ticks[1:] - 0.5)
        return Target(at, local(path, origin), rates)


@dataclass(frozen=True)
class Target:
    interval: int
    path: np.ndarray  # local pose now and 20 subsequent targets
    rates: np.ndarray  # speed and yaw rate at interval midpoints


@dataclass(frozen=True)
class Observation:
    """Everything exposed to a simulated policy. No scene or error callback."""

    history: History
    goal: Target
    disparity: np.ndarray | None = None

    def validate(self):
        self.history.validate()
        goal = self.goal
        if (
            len(self.history.actions) != 1
            or type(goal.interval) is not int
            or goal.interval % INTERVALS
            or not 0 <= goal.interval < MOVING
            or goal.path.shape != (FUTURE + 1, 3)
            or goal.rates.shape != (FUTURE, 2)
            or not np.isfinite(goal.path).all()
            or not np.isfinite(goal.rates).all()
        ):
            raise ValueError("invalid tracking observation")


def wheels(v, turn):
    """Map common and half-difference speed components to limited side speeds."""
    left, right = v - turn, v + turn
    scale = np.maximum(1, np.maximum(abs(left), abs(right)) / MAX_SPEED)
    return np.stack([left / scale, right / scale], axis=-1)


@dataclass(frozen=True)
class Gains:
    """Effective track and lead are plant hypotheses, not surveyed geometry."""

    forward: float = 1.7
    lateral: float = 4.0
    heading: float = 2.2
    track: float = 1.75
    lead: float = 0.16

    def __post_init__(self):
        if not (
            0 < self.forward <= 5
            and 0 < self.lateral <= 12
            and 0 < self.heading <= 5
            and 0.5 <= self.track <= 3.5
            and 0 <= self.lead <= 0.4
        ):
            raise ValueError("tracking gains")


def reference_plan(target, gains):
    """Nominal feedforward with fractional command lead and decaying feedback."""
    n = np.arange(FUTURE)
    idx = n + gains.lead / DT
    v, w = (np.interp(idx, n, signal, right=0) for signal in target.rates.T)
    ex, ey, ephi = target.path[0]
    decay = np.exp(-0.24 * n)
    v = v + decay * float(np.clip(gains.forward * ex, -0.28, 0.28))
    correction = gains.heading * ephi + gains.lateral * ey * max(
        0.15, target.rates[0, 0]
    )
    w = w + decay * float(np.clip(correction, -0.65, 0.65))
    plan = wheels(v, w * (gains.track / 2))
    plan[n + target.interval >= MOVING] = 0
    return plan.astype(np.float32)
