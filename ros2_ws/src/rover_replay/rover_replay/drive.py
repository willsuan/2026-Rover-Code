"""Four-channel, six-wheel kinematics and a first-order virtual plant."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from .geometry import Pose
from .records import finite, natural

CHANNELS = ("left_front_middle", "left_back", "right_front_middle", "right_back")
WHEELS = (
    "left_front",
    "left_middle",
    "left_rear",
    "right_front",
    "right_middle",
    "right_rear",
)
GROUP = (0, 0, 1, 2, 2, 3)


@dataclass(frozen=True, slots=True)
class Geometry:
    left_m: float = 0.14
    right_m: float = 0.14
    track_m: float = 0.93

    def __post_init__(self):
        if (
            not finite(self.left_m, self.right_m, self.track_m)
            or not 0.05 <= self.left_m <= 0.35
            or not 0.05 <= self.right_m <= 0.35
            or not 0.4 <= self.track_m <= 1.8
        ):
            raise ValueError("outside fixture geometry")

    def twist(self, left_radps: float, right_radps: float) -> tuple[float, float]:
        if not finite(left_radps, right_radps):
            raise ValueError("missing wheel speed")
        left, right = self.left_m * left_radps, self.right_m * right_radps
        return (left + right) / 2, (right - left) / self.track_m

    def sides(self, v: float, w: float, limit_mps: float = 1.20) -> tuple[float, float]:
        if not finite(v, w, limit_mps) or limit_mps <= 0:
            raise ValueError("invalid speed")
        half = w * self.track_m / 2
        scale = max(1.0, abs(v - half) / limit_mps, abs(v + half) / limit_mps)
        return (v - half) / scale, (v + half) / scale


def channels(left: float, right: float, signs: tuple[int, ...]) -> tuple[float, ...]:
    if (
        not finite(left, right)
        or len(signs) != 4
        or any(type(s) is not int or s not in {-1, 1} for s in signs)
    ):
        raise ValueError("four signed groups required")
    return tuple(s * x for s, x in zip(signs, (left, left, right, right)))


def wheel_sides(
    rates: tuple[float, ...], *, tolerance: float = 0.8
) -> tuple[float, float]:
    """One separated encoder per side is tolerated. Refuse ambiguous triples."""
    if len(rates) != 6 or not finite(*rates, tolerance) or tolerance <= 0:
        raise ValueError("invalid encoder cohort")

    def side(triple):
        a, b, c = sorted(triple)
        if min(b - a, c - b) > tolerance:
            raise ValueError("wheel disagreement")
        if c - a <= tolerance:
            return (a + b + c) / 3
        if b - a <= tolerance < c - b:
            return (a + b) / 2
        if c - b <= tolerance < b - a:
            return (b + c) / 2
        raise ValueError("ambiguous wheel cohort")

    return side(rates[:3]), side(rates[3:])


@dataclass(frozen=True, slots=True)
class Response:
    delay_ticks: int = 2
    tau_s: float = 0.12
    gain: float = 1.0

    def __post_init__(self):
        natural(self.delay_ticks, 0, 20)
        if (
            not finite(self.tau_s, self.gain)
            or not 0.01 <= self.tau_s <= 2
            or not 0.5 <= self.gain <= 1.5
        ):
            raise ValueError("invalid response")


class _Side:
    def __init__(self, response):
        self.p = response
        self.pending = deque([0.0] * response.delay_ticks)
        self.speed = 0.0

    def advance(self, requested, dt, enabled):
        if enabled:
            self.pending.append(requested)
            target = self.p.gain * self.pending.popleft()
        else:
            self.pending = deque([0.0] * self.p.delay_ticks)
            target = 0.0
        self.speed += (target - self.speed) * (-math.expm1(-dt / self.p.tau_s))
        return self.speed


class Plant:
    """Encoder rates are measured before traction loss in this model."""

    def __init__(
        self,
        pose: Pose,
        geometry: Geometry = Geometry(),
        left: Response = Response(),
        right: Response = Response(),
        period_ms: int = 20,
    ):
        self.pose = pose
        self.geometry = geometry
        self._left = _Side(left)
        self._right = _Side(right)
        self.period_ms = natural(period_ms, 1, 100)
        self.v = self.w = 0.0
        self.rates = (0.0,) * 6

    def step(
        self,
        left_mps: float,
        right_mps: float,
        *,
        enabled: bool,
        grip: tuple[float, float] = (1.0, 1.0),
    ):
        if (
            not finite(left_mps, right_mps, *grip)
            or max(abs(left_mps), abs(right_mps)) > 1.200001
            or len(grip) != 2
            or min(grip) < 0
            or max(grip) > 1.1
            or type(enabled) is not bool
        ):
            raise ValueError("invalid virtual demand")
        dt = self.period_ms / 1000
        left = self._left.advance(left_mps, dt, enabled) / 0.14
        right = self._right.advance(right_mps, dt, enabled) / 0.14
        self.rates = (left,) * 3 + (right,) * 3
        v, w = self.geometry.twist(grip[0] * left, grip[1] * right)
        self.pose = self.pose.integrate(0.5 * (v + self.v), 0.5 * (w + self.w), dt)
        self.v, self.w = v, w
