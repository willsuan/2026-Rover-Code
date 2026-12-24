"""Small causal maps from horizontal local coordinates to a survey frame."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

METHODS = ("local", "last", "smooth", "rigid", "scaled", "heading", "recursive")


@dataclass(frozen=True)
class Tie:
    # Two horizontal measurements of the same physical point at the same time.
    us: int
    along: float
    at: complex
    target: complex
    sigma: float


@dataclass(frozen=True)
class Transform:
    slope: complex = 1.0 + 0j
    offset: complex = 0j

    def __call__(self, p):
        return self.slope * p + self.offset

    @classmethod
    def through(cls, slope, point, value):
        return cls(slope, value - slope * point)


def rotation(angle):
    return complex(math.cos(angle), math.sin(angle))


def fit(ties, scaled, current):
    """A short Huber-weighted complex Procrustes problem. Protect nearly static fixes."""
    # With at most eight ties, use a fixed summation order. Vectorized complex
    # reductions previously varied at 1e-14 m across allocation alignments.
    a = [row.at for row in ties]
    b = [row.target for row in ties]
    s = [row.sigma for row in ties]
    base = [
        math.exp(-(ties[-1].us - row.us) / 36_000_000.0) / row.sigma**2 for row in ties
    ]
    t = current
    for _ in range(5):
        weights = [
            v * min(1.0, 2.5 * q / max(abs(t(x) - y), 1.0e-12))
            for v, q, x, y in zip(base, s, a, b, strict=True)
        ]
        total = math.fsum(weights)
        w = [v / total for v in weights]

        def dot(points):
            return sum((f * x for f, x in zip(w, points, strict=True)), 0j)

        left, right = dot(a), dot(b)
        u = [x - left for x in a]
        variance = math.fsum(f * abs(x) ** 2 for f, x in zip(w, u, strict=True))
        scale = math.fsum(f * x for f, x in zip(w, s, strict=True))
        if variance < max(0.5, 4.0 * scale**2):
            z = current.slope
        else:
            q = (
                dot(x.conjugate() * (y - right) for x, y in zip(u, b, strict=True))
                / variance
            )
            angle = math.atan2(q.imag, q.real)
            z = rotation(min(0.35, max(-0.35, angle)))
            if scaled:
                z *= min(1.06, max(0.94, abs(q)))
        t = Transform.through(z, left, right)
    return t


class Alignment:
    """Apply the current transform at receipt. Past local poses are immutable."""

    def __init__(self, method, start):
        if method not in METHODS:
            raise ValueError("unknown registration method")
        self.method = method
        self.recent = deque([start], maxlen=8)
        self.transform = Transform.through(1.0 + 0j, start.at, start.target)
        self.x = np.array([start.target.real, start.target.imag, 0.0, 0.0])
        self.p = np.diag(
            np.square(
                [start.sigma, start.sigma, 0.05, 0.02 if method == "recursive" else 0.0]
            )
        )

    def _recursive(self, tie):
        # Global endpoint, correction to local heading and log scale. Express the
        # uncertainty at the last accepted capture, not the arrival position.
        old = self.recent[-1]
        dt = (tie.us - old.us) * 1.0e-6
        distance = tie.along - old.along
        shift = self.transform.slope * (tie.at - old.at)
        x = self.x.copy()
        x[:2] += [shift.real, shift.imag]
        f = np.eye(4)
        f[:2, 2] = [-shift.imag, shift.real]
        f[:2, 3] = [shift.real, shift.imag]
        # Noise is a sensitivity assumption, not a calibrated GNSS model.
        var = 0.002**2 * dt + 0.008**2 * distance + (0.003 * distance) ** 2
        yaw = 0.00035**2 * dt + 0.002**2 * distance + (0.00025 * distance) ** 2
        scale = 0.0005**2 * distance if self.method == "recursive" else 0.0
        g = (np.eye(4) + f) * 0.5
        p = f @ self.p @ f.T + g @ np.diag([var, var, yaw, scale]) @ g.T
        innovation = np.array([tie.target.real, tie.target.imag]) - x[:2]
        measurement = tie.sigma**2 * np.eye(2)
        total = p[:2, :2] + measurement
        nis = float(innovation @ np.linalg.solve(total, innovation))
        if not np.isfinite(nis) or nis > 25.0:
            return "innovation"
        measurement *= max(1.0, nis / 6.25)
        gain = np.linalg.solve(p[:2, :2] + measurement, p[:2, :]).T
        x += gain @ innovation
        if abs(x[2]) > 0.35 or abs(x[3]) > 0.06:
            return "map_bounds"
        a = np.eye(4)
        a[:, :2] -= gain
        cov = a @ p @ a.T + gain @ measurement @ gain.T
        self.p = 0.5 * (cov + cov.T)
        self.x = x
        self.transform = Transform.through(
            rotation(x[2]) * math.exp(x[3]), tie.at, complex(*x[:2])
        )
        return "used"

    def correct(self, tie):
        previous = self.recent[-1]
        if (
            tie.us <= previous.us
            or tie.along < previous.along
            or tie.along - previous.along + 1.0e-6 < abs(tie.at - previous.at)
            or not 0.005 <= tie.sigma <= 1.0
            or not math.isfinite(abs(tie.target) + abs(tie.at) + tie.along)
        ):
            raise ValueError("invalid registration tie")
        m = self.method
        if m == "local":
            return "disabled"
        if m in ("last", "smooth"):
            gain = 1.0 if m == "last" else 0.7
            correction = gain * (tie.target - self.transform(tie.at))
            self.transform = Transform(1.0 + 0j, self.transform.offset + correction)
        elif m in ("rigid", "scaled"):
            travel = tie.along - previous.along
            if abs(tie.target - self.transform(tie.at)) > max(
                6.0 * tie.sigma, 0.18 + 0.07 * travel
            ):
                return "innovation"
            self.transform = fit(
                [*list(self.recent)[-7:], tie], m == "scaled", self.transform
            )
        else:
            reason = self._recursive(tie)
            if reason != "used":
                return reason
        self.recent.append(tie)
        return "used"
