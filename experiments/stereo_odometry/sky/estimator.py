"""Incremental attitude correction from timestamped unit-vector observations.

Rotations map the current rectified camera into local east, north, up.
All output translations retain the original stereo length. Positions are
never updated by a measurement or recomputed from a retrospective rotation.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import radians, atan2, sin, cos
import numpy as np

from ..attitude import Reading, exp, log
from .sun import Site

DOWN = np.array([0.0, 0.0, -1.0])
EYE = np.eye(3)
ORIENTATION = np.eye(6)


@dataclass(frozen=True)
class Options:
    noise_deg: float = 0.12  # random walk per square root metre
    sun_deg: float = 0.38
    tilt_deg: float = 1.4
    bias_deg: float = 0.045  # initial uncertainty per metre
    yaw_only: bool = True
    fixed: bool = False

    def __post_init__(self):
        positive = (self.noise_deg, self.sun_deg, self.tilt_deg)
        if any(type(v) not in (int, float) or not 0.001 <= v <= 10 for v in positive):
            raise ValueError("direction noise")
        if type(self.bias_deg) not in (int, float) or not 0 <= self.bias_deg <= 0.4:
            raise ValueError("drift prior")
        if type(self.yaw_only) is not bool or type(self.fixed) is not bool:
            raise ValueError("filter mode")
        if self.fixed and self.bias_deg:
            raise ValueError("fixed gain cannot learn drift")


def clip_norm(v, limit):
    return v * min(1.0, limit / max(1.0e-15, float(np.linalg.norm(v))))


def check_rotation(rotation):
    if (
        not isinstance(rotation, np.ndarray)
        or rotation.shape != (3, 3)
        or not np.isfinite(rotation).all()
        or np.linalg.det(rotation) < 0.99999
        or not np.allclose(rotation.T @ rotation, EYE, atol=1.0e-6, rtol=0)
    ):
        raise ValueError("rotation")


def skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def unit_observation(direction, target):
    """Linearized left rotation on the tangent plane of a unit vector."""
    cross = np.cross(direction, target)
    return cross, EYE - np.outer(direction, direction)


def azimuth_observation(direction, target):
    """Horizontal solar azimuth. Tilt is not corrected by this observation."""
    a = direction[:2] / np.linalg.norm(direction[:2])
    b = target[:2] / np.linalg.norm(target[:2])
    return np.array([0.0, 0.0, atan2(a[0] * b[1] - a[1] * b[0], a @ b)]), np.diag(
        [0.0, 0.0, 1.0]
    )


class Filter:
    """One-step passive readout. A failed time or input check latches the stream."""

    def __init__(self, stamp, rotation, site: Site, options: Options):
        check_rotation(rotation)
        if (
            type(stamp) is not int
            or not isinstance(site, Site)
            or not isinstance(options, Options)
        ):
            raise ValueError("initial clock or options")
        site.direction(stamp)
        self.previous = self.start = stamp
        self.rotation = rotation.astype(float, copy=True)
        self.site = site
        self.options = options
        self.covariance = np.diag(
            np.square(np.deg2rad([0.3] * 3 + [options.bias_deg] * 3))
        )
        self.bias = np.zeros(3)
        self.counts = Counter()
        self.age = {"sun": None, "tilt": None}
        self.seen = {"sun": -1, "tilt": -1}
        self._failed = False

    def _predict(self, turn, distance):
        """Advance the visual rotation by the fractional step to this event."""
        if self.options.fixed:
            self.rotation = self.rotation @ exp(turn)
            return
        step = self.bias * distance
        self.rotation = exp(step) @ self.rotation @ exp(turn)
        # Small world-frame drift per metre. Motion drives its uncertainty.
        a = ORIENTATION.copy()
        a[:3, 3:] = distance * EYE
        p = a @ self.covariance @ a.T
        p[:3, :3] += (radians(self.options.noise_deg) ** 2) * distance * EYE
        p[3:, 3:] += (radians(0.08 * self.options.bias_deg) ** 2) * distance * EYE
        self.covariance = p

    def _update(self, e, rate):
        v = self.rotation @ np.asarray(e.camera_vector)
        if e.source == "tilt":
            target = DOWN
            std = radians(self.options.tilt_deg)
        else:
            target = self.site.direction(e.time_us)
            if target[2] <= sin(radians(5)):
                self.counts["low_sun"] += 1
                return
            if min(np.linalg.norm(v[:2]), np.linalg.norm(target[:2])) < 0.30:
                self.counts["near_zenith"] += 1
                return
            std = radians(self.options.sun_deg)
        if v @ target < cos(radians(20.0)):
            self.counts["outlier_" + e.source] += 1
            return
        if e.source == "sun" and self.options.yaw_only:
            delta, h = azimuth_observation(v, target)
            std /= np.linalg.norm(v[:2])
        else:
            delta, h = unit_observation(v, target)
        if self.options.fixed:
            change = 0.075 * clip_norm(delta, 0.06)
        else:
            # Treat fast camera rotation during uncertain sample timing as noise.
            noise = std**2 + (0.030 * rate) ** 2
            p = self.covariance
            linear = np.zeros((3, 6))
            linear[:, :3] = h
            cross = p @ linear.T
            innovation = linear @ cross + noise * EYE
            distance = float(delta @ np.linalg.solve(innovation, delta))
            if distance > 9:
                self.counts["downweighted_" + e.source] += 1
                noise *= distance / 9
                innovation = linear @ cross + noise * EYE
            gain = np.linalg.solve(innovation, cross.T).T
            # Project out an unobserved heading or tilt. Cross-covariance alone
            # must not make a gravity measurement a new solar direction.
            observable = EYE - np.outer(target, target) if e.source == "tilt" else h
            gain[:3] = observable @ gain[:3]
            gain[3:] = observable @ gain[3:]
            prior = gain @ delta
            fraction = min(
                1.0, radians(0.7) / max(float(np.linalg.norm(prior[:3])), 1.0e-15)
            )
            gain *= fraction
            update = gain @ delta
            change = update[:3]
            self.bias = clip_norm(self.bias + update[3:], radians(0.20))
            left = ORIENTATION - gain @ linear
            updated = left @ p @ left.T + noise * (gain @ gain.T)
            reset = ORIENTATION.copy()
            reset[:3, :3] += 0.5 * skew(change)
            updated = reset @ updated @ reset.T
            self.covariance = 0.5 * (updated + updated.T)
        self.rotation = exp(change) @ self.rotation
        self.counts[e.source] += 1
        self.age[e.source] = e.time_us

    def step(self, stamp, increment, events):
        if self._failed:
            raise ValueError("aborted direction stream")
        self._failed = True
        if (
            type(stamp) is not int
            or not 0 < stamp - self.previous <= 3_000_000
            or not isinstance(increment, np.ndarray)
            or increment.shape != (4, 4)
            or not np.isfinite(increment).all()
            or not np.array_equal(increment[3], [0.0, 0.0, 0.0, 1.0])
        ):
            raise ValueError("time gap or transform")
        check_rotation(increment[:3, :3])
        events = tuple(events)
        seen = self.seen.copy()
        last = -1
        for e in events:
            if (
                not isinstance(e, Reading)
                or e.time_us <= seen[e.source]
                or e.time_us < last
                or e.time_us > stamp
                or not np.isfinite(e.camera_vector).all()
            ):
                raise ValueError("invalid direction ordering")
            last = seen[e.source] = e.time_us
        self.seen = seen
        start = self.rotation.copy()
        dt = stamp - self.previous
        motion = log(increment[:3, :3])
        travel = float(np.linalg.norm(increment[:3, 3]))
        rate = float(np.linalg.norm(motion) * 1.0e6 / dt)
        fraction = 0.0
        for e in events:
            if e.time_us <= self.previous:
                self.counts["expired_" + e.source] += 1
                continue
            current = (e.time_us - self.previous) / dt
            if current > fraction:
                jump = current - fraction
                self._predict(motion * jump, travel * jump)
            self._update(e, rate)
            fraction = current
        if fraction < 1:
            self._predict(motion * (1.0 - fraction), travel * (1.0 - fraction))
            if fraction == 0.0 and not np.any(self.bias):
                # Preserve tiny measured rotations below Rodrigues log resolution.
                self.rotation = start @ increment[:3, :3]
        result = increment.astype(float, copy=True)
        result[:3, :3] = start.T @ self.rotation
        check_rotation(self.rotation)
        self.previous = stamp
        self._failed = False
        return result

    def ages(self):
        return {
            k: None if t is None else self.previous - t for k, t in self.age.items()
        }
