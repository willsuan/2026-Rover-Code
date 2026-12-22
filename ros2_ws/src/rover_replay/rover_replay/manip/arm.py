"""Analytic reach screens for hypothetical three-axis and articulated-wrist fixtures."""

from __future__ import annotations

from dataclasses import dataclass
import math

from ..clock import Stamp
from ..records import finite, identifier, natural

Point = tuple[float, float, float]
Angles = tuple[float, ...]
NAMES = ("turret", "shoulder", "elbow", "wrist_pitch", "wrist_roll")
LOWER = (-2.35, -1.15, -2.67, -2.4, -math.pi)
UPPER = (2.35, 2.25, 2.4, 2.4, math.pi)
RATES = (0.85, 0.74, 0.88, 1.30, 1.65)
ACCEL = (1.1, 1.2, 1.3, 1.9, 2.4)


def direction(yaw: float, pitch: float) -> Point:
    cp = math.cos(pitch)
    return cp * math.cos(yaw), cp * math.sin(yaw), math.sin(pitch)


def offset(p: Point, axis: Point, length: float) -> Point:
    return tuple(a + length * b for a, b in zip(p, axis))


@dataclass(frozen=True, slots=True)
class Target:
    point: Point
    axis: Point
    half_angle: float
    roll: float | None = None

    def __post_init__(self):
        if (
            len(self.point) != 3
            or len(self.axis) != 3
            or not finite(*self.point, *self.axis, self.half_angle)
            or abs(math.hypot(*self.axis) - 1.0) > 1e-6
            or not 0 <= self.half_angle <= math.pi / 2
            or self.roll is not None
            and not finite(self.roll)
        ):
            raise ValueError("target_axis")


@dataclass(frozen=True, slots=True)
class Feedback:
    stamp: Stamp
    seq: int
    calibration: str
    names: tuple[str, ...]
    q: Angles
    referenced: tuple[bool, ...]
    sigma_rad: Angles
    provenance: str


@dataclass(frozen=True, slots=True)
class Chain:
    shoulder: Point
    elbow: Point
    wrist: Point
    tip: Point
    axis: Point
    roll: float


@dataclass(frozen=True, slots=True)
class Model:
    """Fixture coordinates use an arm origin on the virtual deck. Zero angles point forward."""

    axes: int = 5
    upper: float = 0.36
    lower: float = 0.32
    tool: float = 0.105
    height: float = 0.40
    zero: Angles = (0.0, 0.0, 0.0, 0.0)
    calibration: str = "fixture-arm-v1"

    def __post_init__(self):
        identifier(self.calibration)
        if (
            type(self.axes) is not int
            or self.axes not in (3, 5)
            or len(self.zero) != 4
            or not finite(self.upper, self.lower, self.tool, self.height, *self.zero)
            or not all(
                0.025 < x < 1.0
                for x in (self.upper, self.lower, self.tool, self.height)
            )
            or max(map(abs, self.zero)) > 0.10
            or (self.axes == 3 and self.zero[3] != 0)
        ):
            raise ValueError("unknown_geometry")

    def within(self, q: Angles) -> bool:
        return (
            len(q) == self.axes
            and finite(*q)
            and all(lo <= x <= hi for x, lo, hi in zip(q, LOWER, UPPER))
        )

    def measured(
        self, sample: Feedback, ms: int, epoch: int, previous_seq: int = 0
    ) -> Angles:
        if (
            sample.provenance != "measured"
            or sample.calibration != self.calibration
            or tuple(sample.names) != NAMES[: self.axes]
            or len(sample.referenced) != self.axes
            or not all(x is True for x in sample.referenced)
        ):
            raise ValueError("unreferenced")
        if (
            natural(sample.seq, 1) <= natural(previous_seq)
            or sample.stamp.age(ms, epoch) >= 60
            or not self.within(sample.q)
            or len(sample.sigma_rad) != self.axes
            or not finite(*sample.sigma_rad)
            or not all(0 < x <= 0.005 for x in sample.sigma_rad)
        ):
            raise ValueError("joint_feedback")
        return tuple(sample.q)

    def forward(self, q: Angles) -> Chain:
        if not self.within(q):
            raise ValueError("joint_limit")
        t, a, b = (q[i] + self.zero[i] for i in range(3))
        wrist = q[3] + self.zero[3] if self.axes == 5 else 0.0
        p = (0.0, 0.0, self.height)
        elbow = offset(p, direction(t, a), self.upper)
        end = offset(elbow, direction(t, a + b), self.lower)
        axis = direction(t, a + b + wrist)
        return Chain(
            p,
            elbow,
            end,
            offset(end, axis, self.tool),
            axis,
            q[4] if self.axes == 5 else 0.0,
        )

    def solutions(self, goal: Target, seed: Angles) -> list[Angles]:
        """Find both elbow branches and screen the exact approach cone.

        A yaw/pitch chain cannot set tool azimuth independently. The search
        samples feasible pitch offsets. Failure is a refusal, not a proof
        of global infeasibility for all possible configurations.
        """
        if not self.within(seed):
            raise ValueError("joint_limit")
        if goal.roll is not None and self.axes != 5:
            raise ValueError("unobserved_wrist")
        x, y, z = goal.point
        r = math.hypot(x, y)
        if r < 0.035:
            return []
        t = math.atan2(y, x)
        target_pitch = math.atan2(
            goal.axis[2], goal.axis[0] * math.cos(t) + goal.axis[1] * math.sin(t)
        )
        if self.axes == 3:
            pitches = [0.0]
        else:
            pitches = [target_pitch]
            if goal.half_angle:
                pitches.extend(
                    target_pitch + goal.half_angle * k / 4
                    for k in (1, -1, 2, -2, 3, -3, 4, -4)
                )
        result = []
        for pitch in pitches:
            tool = self.tool if self.axes == 5 else 0.0
            lower = self.lower + self.tool - tool
            dx = r - tool * math.cos(pitch)
            dz = z - self.height - tool * math.sin(pitch)
            cb = (dx * dx + dz * dz - self.upper**2 - lower**2) / (
                2 * self.upper * lower
            )
            if abs(cb) > 1.0:
                continue
            for b in (-math.acos(cb), math.acos(cb)):
                if abs(math.sin(b)) < 0.12:
                    continue
                a = math.atan2(dz, dx) - math.atan2(
                    lower * math.sin(b), self.upper + lower * cb
                )
                q = (t - self.zero[0], a - self.zero[1], b - self.zero[2])
                if self.axes == 5:
                    roll = seed[4] if goal.roll is None else goal.roll
                    q += (pitch - a - b - self.zero[3], roll)
                if not self.within(q):
                    continue
                chain = self.forward(q)
                cosine = sum(x * y for x, y in zip(chain.axis, goal.axis))
                if (
                    cosine + 1e-10 < math.cos(goal.half_angle)
                    or math.dist(chain.tip, goal.point) > 1e-7
                ):
                    continue
                effort = sum(((a - b) / v) ** 2 for a, b, v in zip(seed, q, RATES))
                score = effort + 8 * (1 - min(1.0, cosine)) + 0.01 / math.sin(b) ** 2
                result.append((score, q))
        return [q for _, q in sorted(result)]

    def minimum_duration(self, start: Angles, end: Angles) -> float:
        # Maxima of the normalized rest-to-rest quintic and its derivatives.
        if not self.within(start) or not self.within(end):
            raise ValueError("joint_limit")
        return max(
            max(1.875 * abs(b - a) / v, math.sqrt(5.774 * abs(b - a) / acc))
            for a, b, v, acc in zip(start, end, RATES, ACCEL)
        )
