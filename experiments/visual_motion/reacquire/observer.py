"""Causal pose correction layered over the unchanged adjacent-frame observer.

All timings here are observation indices. There is no inference about the
physical time of receipt, camera health, stationary status or safe actuation.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

from rover_replay.geometry import Pose
from rover_replay.records import natural
from stereo_quality.data import Images
from .. import online, imu, profile, fusion
from . import alignment, features as F, metric, spectrum


@dataclass(frozen=True)
class Adjustment:
    method: str
    projection: str
    reason: str
    correction: tuple[float, float]
    weight: float
    peak: float
    margin: float
    disagreement_m: float


def estimate(e, method, model=None):
    """Dispatch only the projections needed by one locked variant."""
    if method not in F.METHODS:
        raise ValueError("registration method")
    e.check()
    projection = "nominal"
    if method == "prior":
        return Adjustment(method, projection, "prior", (0.0, 0.0), 0.0, 0.0, 0.0, 0.0)
    if method in ("left", "ordinary", "checked"):
        r = metric.match(e)
        peak = r.left if method == "left" else r.both
        use = peak.valid and (method != "checked" or r.guarded)
        fraction = float(use)
    else:
        alt = None
        if method in ("projected", "limited") or method.startswith("projected_"):
            candidate = alignment.hypothesis(e)
            projection = candidate.status
            alt = candidate.match
        r = alt if alt is not None else spectrum.match(metric.grids(e))
        peak = r.both
        use = F.present(r)
        name = method.removeprefix("projected_")
        if name in F.FITTED:
            if model is None:
                raise ValueError("registration weights required")
            fraction = (
                float(model.fraction(name, F.vector(e, r)[None])[0]) if use else 0.0
            )
        elif name in ("limited", "guarded"):
            fraction = float(F.accepted(r))
        else:
            fraction = float(use)
    change = fraction * peak.shift
    if not 0.0 <= fraction <= 1.0 or not np.isfinite(change).all():
        raise ValueError("unbounded registration")
    if fraction:
        reason = ""
    elif not peak.valid or not use:
        reason = "weak" if not peak.valid or method != "checked" else "rejected"
    else:
        reason = "rejected"
    return Adjustment(
        method,
        projection,
        reason,
        tuple(map(float, change)),
        fraction,
        peak.best,
        peak.margin,
        r.difference,
    )


@dataclass(frozen=True)
class Update:
    pose: Pose
    prior: online.Output
    adjustment: Adjustment | None
    exposure: metric.Exposure | None


def snapshot(frame):
    if frame is None:
        return None
    if type(frame) is not Images or frame.camera != profile.load()[1].calibration:
        raise ValueError("different recovery camera")
    return np.stack([frame.left, frame.right])


class Recovery:
    """Rigid offset applied only on receipt. Never alter velocity or gyro yaw."""

    def __init__(self, up, first, method, model=None):
        if method not in F.METHODS or (
            method.removeprefix("projected_") in F.FITTED and model is None
        ):
            raise ValueError("unknown recovery settings")
        self.method = method
        self._model = model
        self._attitude = imu.Attitude(up)
        self._pixels = snapshot(first)
        self._stamp = 0
        self._anchor = Pose(0.0, 0.0, 0.0)
        self._last_seen = first is not None
        self._position = np.zeros(2)
        self._count = 0
        self._failed = False

    def advance(self, index, reading, rates, frame):
        if self._failed:
            raise ValueError("aborted camera recovery")
        self._failed = True
        motion = reading.motion
        if (
            natural(index, 1, online.L.MAX_BLOCKS) != self._count + 1
            or motion.block != index
            or ((frame is None or not self._last_seen) and not motion.missing)
        ):
            raise ValueError("inconsistent exposure history")
        delta = self._attitude.advance(rates)
        current = snapshot(frame)
        e = None
        adj = None
        if self._pixels is not None:
            if self._stamp == index - 1:
                self._orientation = delta.horizontal_from_previous
                self._last = self._orientation
                self._path = np.zeros(3)
            self._last = self._last @ delta.previous_from_current
            vx, vy = motion.velocity
            turn = 0.1 * motion.yaw_rate
            heading = self._path[2] + 0.5 * turn
            c, s = math.cos(heading), math.sin(heading)
            self._path += np.array(
                [0.1 * (c * vx - s * vy), 0.1 * (s * vx + c * vy), turn]
            )
            if current is not None and index > self._stamp + 1:
                span = index - self._stamp
                if span > 13 or np.linalg.norm(self._path[:2]) > 2.6:
                    adj = Adjustment(
                        self.method,
                        "none",
                        "out_of_range",
                        (0.0, 0.0),
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    )
                else:
                    if not np.allclose(
                        self._anchor.local(motion.pose.x, motion.pose.y),
                        self._path[:2],
                        atol=1e-9,
                        rtol=0.0,
                    ):
                        raise ValueError("blind segment and estimated pose disagree")
                    e = metric.Exposure(
                        np.stack([self._pixels, current]),
                        np.stack([self._orientation, self._last]),
                        self._path[:2].copy(),
                        span,
                    )
                    adj = estimate(e, self.method, self._model)
                    c, s = math.cos(self._anchor.yaw), math.sin(self._anchor.yaw)
                    dx, dy = adj.correction
                    self._position += np.array([c * dx - s * dy, s * dx + c * dy])

        if current is not None:
            self._pixels = current
            self._anchor = motion.pose
            self._stamp = index
        self._last_seen = current is not None
        self._count = index
        p = motion.pose
        pose = Pose(
            float(p.x + self._position[0]), float(p.y + self._position[1]), p.yaw
        )
        self._failed = False
        return Update(pose, reading, adj, e)


class Tracker:
    """One drive. Zero-corrected body gyro, no encoders, calibrated image pairs."""

    def __init__(self, up, first, method, model=None):
        gate, mount = profile.load()
        self._camera = online.Track("none", fusion.PRIMARY, mount, up, first, gate)
        self._recovery = Recovery(up, first, method, model)
        self._failed = False

    def update(self, index, commands, rates, current):
        if self._failed:
            raise ValueError("aborted recovery drive")
        self._failed = True
        reading = self._camera.update(index, commands, None, rates, current)
        result = self._recovery.advance(index, reading, rates, current)
        self._failed = False
        return result
