"""Planar body coordinates are forward, left. Angles increase counterclockwise."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .records import finite


def wrap(x: float) -> float:
    return math.atan2(math.sin(x), math.cos(x))


@dataclass(frozen=True, slots=True)
class Pose:
    x: float
    y: float
    yaw: float

    def __post_init__(self):
        if not finite(self.x, self.y, self.yaw):
            raise ValueError("invalid pose")

    def point(self, forward: float, left: float) -> tuple[float, float]:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.x + c * forward - s * left, self.y + s * forward + c * left

    def local(self, x: float, y: float) -> tuple[float, float]:
        dx, dy = x - self.x, y - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return c * dx + s * dy, -s * dx + c * dy

    def integrate(self, v: float, w: float, dt: float) -> Pose:
        if not finite(v, w, dt) or dt < 0:
            raise ValueError("invalid motion")
        half = w * dt / 2
        distance = v * dt * (math.sin(half) / half if abs(half) > 1e-8 else 1.0)
        mid = self.yaw + half
        return Pose(
            self.x + distance * math.cos(mid),
            self.y + distance * math.sin(mid),
            wrap(self.yaw + 2 * half),
        )

    def relative(self, other: Pose) -> Pose:
        """T_self_other given both transforms relative to a common frame."""
        return Pose(*self.local(other.x, other.y), wrap(other.yaw - self.yaw))

    def compose(self, other: Pose) -> Pose:
        return Pose(*self.point(other.x, other.y), wrap(self.yaw + other.yaw))


@dataclass(frozen=True, slots=True)
class Footprint:
    # Rounded up from the wheel locations in the simulator, before accessories.
    front: float = 0.60
    rear: float = 0.62
    half_width: float = 0.51

    def __post_init__(self):
        if (
            not finite(self.front, self.rear, self.half_width)
            or min(self.front, self.rear, self.half_width) <= 0
        ):
            raise ValueError("unknown footprint")

    @property
    def radius(self):
        return math.hypot(max(self.front, self.rear), self.half_width)

    def clearance(
        self, pose: Pose, center: tuple[float, float], radius: float = 0.0
    ) -> float:
        """Signed distance from a circle to the nearest body surface, in metres."""
        if not finite(*center, radius) or radius < 0:
            raise ValueError("invalid obstacle")
        x, y = pose.local(*center)
        dx = max(x - self.front, -x - self.rear)
        dy = abs(y) - self.half_width
        return math.hypot(max(0.0, dx), max(0.0, dy)) + min(max(dx, dy), 0.0) - radius
