"""In-process navigation goal lifecycle and a bounded pure-pursuit tracker."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .geometry import Pose, wrap
from .planning import Plan, Terrain
from .records import WRITERS, identifier, natural, finite


@dataclass(frozen=True, slots=True)
class Graph:
    datum: str
    active: tuple[str, ...]
    transforms: tuple[tuple[str, str], ...]
    clock: str
    coverage: bool
    parked_aircraft: bool

    def check(self, datum):
        if self.datum != datum:
            raise ValueError("datum")
        if self.clock != "virtual_ms" or self.parked_aircraft is not True:
            raise ValueError("clock_or_aircraft")
        if self.coverage is not True:
            raise ValueError("costmap_input")
        if len(self.active) != 4 or set(self.active) != {
            "planner",
            "controller",
            "navigator",
            "localizer",
        }:
            raise ValueError("lifecycle")
        expected = {
            k: WRITERS[k] for k in ("map_to_odom", "odom_to_base", "left_optical")
        }
        if len(self.transforms) != 3 or dict(self.transforms) != expected:
            raise ValueError("tf_ownership")


def fixture_graph() -> Graph:
    return Graph(
        "local-enu-v1",
        ("planner", "controller", "navigator", "localizer"),
        tuple(
            (key, WRITERS[key])
            for key in ("map_to_odom", "odom_to_base", "left_optical")
        ),
        "virtual_ms",
        True,
        True,
    )


@dataclass(frozen=True, slots=True)
class Proposal:
    speed: float
    yaw_rate: float
    state: str


def clamp(x, maximum):
    return min(maximum, max(-maximum, x))


class Navigator:
    """Admits only local map goals. Finishing a path does not verify arrival."""

    def __init__(self, terrain: Terrain, datum="local-enu-v1"):
        self.terrain = terrain
        self.datum = identifier(datum)
        self.goal = None
        self._last = -1
        self._known = set()
        self.status = "idle"
        self.plan: Plan | None = None

    def start(
        self,
        ms: int,
        goal_id: str,
        pose: Pose,
        target: tuple[float, float],
        graph: Graph,
        *,
        timeout_ms: int = 90000,
        final_yaw: float | None = None,
        slope_weight: float = 1.0,
    ) -> Plan:
        identifier(goal_id)
        natural(timeout_ms, 1, 3_600_000)
        if (
            self.goal
            or goal_id in self._known
            or natural(ms) < self._last
            or (final_yaw is not None and not finite(final_yaw))
        ):
            raise ValueError("invalid_goal")
        graph.check(self.datum)
        self.plan = self.terrain.solve(
            (pose.x, pose.y), target, slope_weight=slope_weight, margin_m=1.85
        )
        self._known.add(goal_id)
        self.goal = goal_id
        self._deadline = ms + timeout_ms
        self._last = self._progress = ms
        self._index = 0
        self._best_distance = math.inf
        self._final_yaw = final_yaw
        self.status = "tracking"
        return self.plan

    def cancel(self, goal_id):
        if goal_id != self.goal or not self.goal:
            return False
        self._finish("canceled")
        return True

    def _finish(self, reason):
        self.goal = None
        self.status = reason
        return Proposal(0.0, 0.0, reason)

    def update(self, ms: int, pose: Pose, graph: Graph, health: str) -> Proposal:
        if not self.goal:
            return Proposal(0.0, 0.0, self.status)
        if natural(ms) < self._last:
            return self._finish("clock_rewind")
        self._last = ms
        if ms >= self._deadline:
            return self._finish("deadline")
        if health != "ok":
            return self._finish("localization")
        try:
            graph.check(self.datum)
        except ValueError as exc:
            return self._finish(str(exc))
        here = (pose.x, pose.y)
        if not self.terrain.free_segment(here, here):
            return self._finish("blocked")
        points = self.plan.points
        remaining = math.dist(here, points[-1])
        if remaining <= 0.14:
            if self._final_yaw is None:
                return self._finish("staged")
            error = wrap(self._final_yaw - pose.yaw)
            if abs(error) <= 0.035:
                return self._finish("staged")
            if ms - self._progress > 9000:
                return self._finish("stalled")
            return Proposal(0.0, clamp(2.1 * error, 0.68), "orienting")
        # Bounded look-ahead avoids jumping ahead across parallel path sections.
        nearest = min(
            range(self._index, min(self._index + 9, len(points))),
            key=lambda i: math.dist(here, points[i]),
        )
        if nearest > self._index or remaining + 0.05 < self._best_distance:
            self._progress = ms
            self._best_distance = remaining
        self._index = nearest
        if ms - self._progress > 5000:
            return self._finish("stalled")
        if math.dist(here, points[nearest]) > 1.0:
            return self._finish("off_path")
        selected = None
        for i in range(nearest, len(points)):
            p = points[i]
            dist = math.dist(here, p)
            if dist > 1.1:
                break
            if self.terrain.free_segment(here, p):
                selected = p
            if dist >= 0.80:
                break
        if selected is None or math.dist(here, selected) < 0.02:
            return self._finish("blocked")
        forward, left = pose.local(*selected)
        angle = math.atan2(left, forward)
        if abs(angle) > 0.78:
            return Proposal(0.0, clamp(1.6 * angle, 0.85), "turning")
        speed = min(0.70, 1.1 * remaining) * max(0.25, math.cos(angle) ** 2)
        turn = 2 * speed * left / max(0.04, left * left + forward * forward)
        return Proposal(speed, clamp(turn, 0.85), "tracking")
