"""Continuous local odometry and a separate fixed-lag planar EKF.

Global states are x, y, yaw, z gyro bias, forward scale. Position fixes
observe a displaced antenna. Local odometry never jumps on a global update.
All recorded fixes arrive in capture order and align with a motion tick.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .clock import Stamp
from .drive import Geometry, wheel_sides
from .geometry import Pose, wrap
from .records import finite, natural, identifier


@dataclass(frozen=True, slots=True)
class Motion:
    stamp: Stamp
    rates: tuple[float, ...]
    gyro_radps: float


@dataclass(frozen=True, slots=True)
class Fix:
    stamp: Stamp
    east: float
    north: float
    sigma_m: float
    datum: str
    heading: float | None = None
    sigma_rad: float | None = None


@dataclass(frozen=True, slots=True)
class Innovation:
    accepted: bool
    reason: str
    nis: float | None
    heading_used: bool = False


@dataclass(slots=True)
class _Node:
    ms: int
    local: Pose
    x: np.ndarray
    p: np.ndarray
    speed: float
    turn: float
    dt: float


def _predict(prev: _Node, speed: float, gyro: float, dt: float):
    x = prev.x.copy()
    half = (gyro - x[3]) * dt * 0.5
    mid = x[2] + half
    c, s = math.cos(mid), math.sin(mid)
    dist = speed * x[4] * dt
    dx, dy = dist * c, dist * s
    x[0] += dx
    x[1] += dy
    x[2] = wrap(x[2] + 2 * half)
    f = np.eye(5)
    f[0, 2], f[1, 2] = -dy, dx
    f[0, 3], f[1, 3], f[2, 3] = dy * dt / 2, -dx * dt / 2, -dt
    f[0, 4], f[1, 4] = speed * c * dt, speed * s * dt
    # Process noise per second. Hypotheses for this fixture, with extra
    # lateral uncertainty while turning on a skid-steer chassis.
    q = 0.004 + 0.014 * abs(speed) + 0.014 * abs(gyro)
    p = f @ prev.p @ f.T
    p.flat[::6] += np.array([q * q, q * q, 0.006**2, 0.0004**2, 0.003**2]) * dt
    return x, p


def _update(x, p, h, r, innovation, limit):
    s = h @ p @ h.T + r
    # The matrices are 1x1 or 2x2 in this estimator.
    inv = np.linalg.inv(s)
    nis = float(innovation @ inv @ innovation)
    if not math.isfinite(nis) or nis > limit:
        return x, p, nis, False
    k = p @ h.T @ inv
    corrected = x + k @ innovation
    corrected[2] = wrap(corrected[2])
    a = np.eye(5) - k @ h
    cov = a @ p @ a.T + k @ r @ k.T
    return corrected, (cov + cov.T) * 0.5, nis, True


class Localizer:
    def __init__(
        self,
        initial: Pose,
        epoch: int,
        datum: str,
        *,
        ms: int = 0,
        geometry: Geometry = Geometry(),
        antenna=(0.22, -0.08),
        initial_bias: float = 0.0,
    ):
        self.epoch = natural(epoch, 1)
        self.datum = identifier(datum)
        self.geometry = geometry
        if (
            len(antenna) != 2
            or not finite(*antenna, initial_bias)
            or math.hypot(*antenna) > 1
            or abs(initial_bias) > 0.1
        ):
            raise ValueError("antenna or initial bias")
        self.antenna = tuple(antenna)
        self._nodes = deque(
            [
                _Node(
                    natural(ms),
                    Pose(0, 0, 0),
                    np.array(
                        [initial.x, initial.y, initial.yaw, initial_bias, 1.0], float
                    ),
                    np.diag(np.square([0.15, 0.15, 0.07, 0.02, 0.09])),
                    0.0,
                    0.0,
                    0.0,
                )
            ]
        )
        self._last_fix = -1
        self._last_seen = -1
        self._last_receive = ms
        self._fault = False

    @property
    def ms(self):
        return self._nodes[-1].ms

    @property
    def local(self) -> Pose:
        return self._nodes[-1].local

    @property
    def global_pose(self) -> Pose:
        return Pose(*map(float, self._nodes[-1].x[:3]))

    @property
    def map_odom(self) -> Pose:
        return self.global_pose.compose(self.local.relative(Pose(0.0, 0.0, 0.0)))

    @property
    def covariance(self):
        return self._nodes[-1].p.copy()

    @property
    def bias_scale(self):
        return tuple(map(float, self._nodes[-1].x[3:]))

    def health(self, now: int) -> str:
        if self._fault:
            return "sensor_fault"
        if natural(now) < self.ms or now - self.ms >= 60:
            return "motion_age"
        if self._last_fix < 0 or now - self._last_fix >= 1500:
            return "fix_age"
        cov = self._nodes[-1].p
        if (
            not np.isfinite(cov).all()
            or max(cov[0, 0], cov[1, 1]) > 0.25**2
            or cov[2, 2] > 0.16**2
        ):
            return "uncertainty"
        return "ok"

    def motion(self, m: Motion):
        prev = self._nodes[-1]
        delta = m.stamp.ms - prev.ms
        try:
            if (
                self._fault
                or m.stamp.epoch != self.epoch
                or not 5 <= delta <= 60
                or not finite(m.gyro_radps)
                or abs(m.gyro_radps) > 3
            ):
                raise ValueError("motion discontinuity")
            left, right = wheel_sides(m.rates)
            speed, turn = self.geometry.twist(left, right)
            if abs(speed) > 1.6 or abs(turn - m.gyro_radps) > 0.85:
                raise ValueError("implausible wheel or gyro sample")
        except ValueError:
            self._fault = True
            raise
        dt = delta / 1000
        x, p = _predict(prev, speed, m.gyro_radps, dt)
        local = prev.local.integrate(
            speed * float(prev.x[4]), m.gyro_radps - float(prev.x[3]), dt
        )
        self._nodes.append(_Node(m.stamp.ms, local, x, p, speed, m.gyro_radps, dt))
        while self._nodes[0].ms < self.ms - 600:
            self._nodes.popleft()

    def fix(self, f: Fix, received: int) -> Innovation:
        if (
            self._fault
            or natural(received) < self._last_receive
            or received < self.ms
            or received - self.ms >= 60
        ):
            return Innovation(False, "clock", None)
        self._last_receive = received
        if f.datum != self.datum:
            return Innovation(False, "datum", None)
        if (
            f.stamp.epoch != self.epoch
            or f.stamp.ms > self.ms
            or f.stamp.ms <= self._last_seen
        ):
            return Innovation(False, "order", None)
        if f.stamp.age(received, self.epoch) >= 400:
            return Innovation(False, "age", None)
        if (
            not finite(f.east, f.north, f.sigma_m)
            or not 0.005 <= f.sigma_m <= 0.5
            or (f.heading is None) != (f.sigma_rad is None)
            or (
                f.heading is not None
                and (
                    not finite(f.heading, f.sigma_rad)
                    or not 0.001 <= f.sigma_rad <= 0.3
                )
            )
        ):
            return Innovation(False, "quality", None)
        index = next(
            (i for i, node in enumerate(self._nodes) if node.ms == f.stamp.ms), None
        )
        if index is None:
            return Innovation(False, "missing_transform", None)
        self._last_seen = f.stamp.ms
        node = self._nodes[index]
        x, p = node.x, node.p
        a, b = self.antenna
        c, s = math.cos(x[2]), math.sin(x[2])
        dx, dy = c * a - s * b, s * a + c * b
        h = np.array([[1.0, 0.0, -dy, 0.0, 0.0], [0.0, 1.0, dx, 0.0, 0.0]])
        residual = np.array([f.east - x[0] - dx, f.north - x[1] - dy])
        variance = f.sigma_m**2 + (f.stamp.error_ms * 0.002) ** 2
        x, p, nis, ok = _update(x, p, h, np.eye(2) * variance, residual, 13.82)
        if not ok:
            return Innovation(False, "innovation", nis)
        heading_used = False
        if f.heading is not None:
            x, p, _, heading_used = _update(
                x,
                p,
                np.array([[0.0, 0.0, 1.0, 0.0, 0.0]]),
                np.array([[f.sigma_rad**2]]),
                np.array([wrap(f.heading - x[2])]),
                10.83,
            )
        if not 0.65 < x[4] < 1.35 or abs(x[3]) > 0.15:
            return Innovation(False, "state_bounds", nis)
        node.x, node.p = x, p
        for k in range(index + 1, len(self._nodes)):
            later = self._nodes[k]
            later.x, later.p = _predict(
                self._nodes[k - 1], later.speed, later.turn, later.dt
            )
        self._last_fix = node.ms
        return Innovation(True, "accepted", nis, heading_used)

    def at(self, stamp: Stamp) -> Pose:
        """Interpolate only continuous odometry at exposure, never map jumps."""
        if self._fault or stamp.epoch != self.epoch:
            raise ValueError("invalid transform epoch")
        previous = None
        for node in self._nodes:
            if stamp.ms == node.ms:
                return node.local
            if stamp.ms < node.ms:
                if previous is None:
                    break
                t = (stamp.ms - previous.ms) / (node.ms - previous.ms)
                a, b = previous.local, node.local
                return Pose(
                    a.x + t * (b.x - a.x),
                    a.y + t * (b.y - a.y),
                    wrap(a.yaw + t * wrap(b.yaw - a.yaw)),
                )
            previous = node
        raise ValueError("missing transform at exposure")
