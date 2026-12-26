"""Passive, single-decision suspension forecasts from available observations only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from corridor_study import surface
from . import geometry


STEP_MS = 20
INTERVAL_MS = 200
HORIZON_MS = 600
OFFSETS = np.arange(0, HORIZON_MS + 1, STEP_MS)
RULES = ("twist", "uncorrected", "current", "plan", "lateral", "confirmed")


def propagate(pose, velocity):
    """Integrate a constant body twist, including the zero-turn limit."""
    vx, vy, rate = np.asarray(velocity, dtype=np.float64)
    x, y, yaw = pose
    t = OFFSETS * 0.001
    half = 0.5 * rate * t
    distance = t * np.sinc(half / np.pi)
    c, s = np.cos(yaw + half), np.sin(yaw + half)
    return np.column_stack(
        (
            x + distance * (c * vx - s * vy),
            y + distance * (s * vx + c * vy),
            yaw + 2.0 * half,
        )
    )


@dataclass(frozen=True)
class Reading:
    ms: int
    pose: np.ndarray
    prior: np.ndarray
    velocity: np.ndarray
    forecast: np.ndarray
    drift_m: float
    gaps_m: dict[str, float]
    flags: dict[str, bool]


class Monitor:
    """The preflight map and reference stay fixed for the entire route."""

    def __init__(self, intended, origin, boxes):
        self.origin = np.copy(origin)
        self.path = surface.camera_frame(intended[None], self.origin)[0]
        if len(self.path) == 0 or np.any(np.diff(self.path[:, 0]) < 0):
            raise ValueError("forward reference required")
        self.boxes = np.array(boxes, dtype=np.float64)
        if self.boxes.shape == (0,):
            self.boxes = self.boxes.reshape(0, 5)
        if self.boxes.ndim != 2 or self.boxes.shape[1] != 5:
            raise ValueError("block dimensions")
        self.available = 1 <= len(self.boxes) <= 32
        self.ms = 0
        self.previous = False

    def observe(self, applied, feedback, velocity):
        """Consume one pair of pose estimates and a single completed motion sample."""
        if np.shape(velocity) != (3,) or not np.isfinite(velocity).all():
            raise ValueError("one finite body motion sample required")
        if self.ms == 0 and np.any(velocity):
            raise ValueError("no measured velocity at departure")
        pair = np.stack([applied, feedback])
        q, prior = surface.camera_frame(pair[None], self.origin)[0]
        future = propagate(q, velocity)
        dy = float(q[1] - np.interp(q[0], self.path[:, 0], self.path[:, 1]))
        gaps = {}
        if self.available:
            indices = (self.ms + OFFSETS) // STEP_MS
            plan = self.path[np.minimum(indices, len(self.path) - 1)]
            scans = np.stack([future, propagate(prior, velocity), plan])
            # The second channel is tire separation. This study addresses
            # non-tire strikes and checks only the suspension capsules.
            values = geometry.clearance(scans, self.boxes)[:, :, 0].min(axis=1)
            now = geometry.clearance(q[None, None], self.boxes)[0, :, 0].min()
            gaps = dict(
                twist=float(values[0]),
                uncorrected=float(values[1]),
                plan=float(values[2]),
                current=float(now),
            )
        flags = {k: k in gaps and gaps[k] <= 0.0 for k in RULES}
        flags["lateral"] = abs(dy) >= 0.050
        flags["confirmed"] = flags["twist"] and self.previous
        result = Reading(self.ms, q, prior, np.copy(velocity), future, dy, gaps, flags)
        self.previous = flags["twist"]
        self.ms += INTERVAL_MS
        return result


def readings(monitor, *, applied, feedback, motion, calls):
    """Replay one callback at a time. An array tail may contain padding."""
    if not 0 <= calls <= min(len(applied), len(feedback)) or 2 * (calls - 1) > len(
        motion
    ):
        raise ValueError("missing observation at decision")
    for j in range(calls):
        # The controller receives two 100 ms samples per decision. Index
        # 2*j would end after the decision and is deliberately excluded.
        velocity = np.zeros(3) if j == 0 else motion[2 * j - 1]
        yield monitor.observe(applied[j], feedback[j], velocity)


def first_alerts(records):
    first = dict.fromkeys(RULES)
    for observation in records:
        for name, signal in observation.flags.items():
            if signal and first[name] is None:
                first[name] = observation.ms
    return first
