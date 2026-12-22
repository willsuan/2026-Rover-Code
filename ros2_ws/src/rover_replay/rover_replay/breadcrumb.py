"""One-way reverse traversal of an observed centerline in a local map."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
import math

from .geometry import Pose
from .navigation import Proposal, clamp
from .records import natural, finite

XY = tuple[float, float]


@dataclass(frozen=True, slots=True)
class Route:
    points: tuple[XY, ...]
    distance: tuple[float, ...]

    @classmethod
    def make(cls, points):
        points = tuple(points)
        if not 2 <= len(points) <= 2000 or any(
            len(p) != 2 or not finite(*p) for p in points
        ):
            raise ValueError("trail_shape")
        steps = [math.dist(a, b) for a, b in zip(points, points[1:])]
        if not all(0 < d <= 0.40 for d in steps):
            raise ValueError("trail_gap")
        distance = [0.0]
        for d in steps:
            distance.append(distance[-1] + d)
        return cls(points, tuple(distance))

    @property
    def length(self):
        return self.distance[-1]

    def index(self, s):
        return min(len(self.points) - 2, max(0, bisect_left(self.distance, s) - 1))

    def at(self, s: float) -> XY:
        if not finite(s) or not 0 <= s <= self.length:
            raise ValueError("outside_trail")
        i = self.index(s)
        a, b = self.points[i : i + 2]
        t = (s - self.distance[i]) / (self.distance[i + 1] - self.distance[i])
        return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))

    def project(self, here: XY, low: float, high: float):
        """Search only the permitted arc window, including intersections."""
        if not finite(*here, low, high) or not 0 <= low <= high <= self.length:
            raise ValueError("outside_trail")
        best = (math.inf, low)
        for i in range(self.index(low), self.index(high) + 1):
            a, b = self.points[i : i + 2]
            begin, end = self.distance[i : i + 2]
            dx, dy = b[0] - a[0], b[1] - a[1]
            d = end - begin
            along = ((here[0] - a[0]) * dx + (here[1] - a[1]) * dy) / d
            s = max(low, begin, min(high, end, begin + along))
            t = (s - begin) / d
            gap = math.hypot(here[0] - a[0] - t * dx, here[1] - a[1] - t * dy)
            best = min(best, (gap, s))
        return best

    def prefix(self, metres):
        if metres is None:
            if self.length < 0.4:
                raise ValueError("insufficient_history")
            return self
        if not finite(metres) or not 0.4 <= metres <= self.length:
            raise ValueError("outside_trail")
        i = bisect_left(self.distance, metres)
        return Route.make((*self.points[:i], self.at(metres)))


class Breadcrumbs:
    def __init__(self):
        self._last = None
        self._ms = None
        self._points = []
        self._closed = False

    def add(self, ms: int, pose: Pose):
        natural(ms)
        here = (pose.x, pose.y)
        if (
            self._closed
            or self._ms is not None
            and (not 0 < ms - self._ms <= 60 or math.dist(here, self._last) > 0.22)
        ):
            self._closed = True
            raise ValueError("trail_discontinuity")
        if not self._points or math.dist(here, self._points[-1]) >= 0.13:
            self._points.append(here)
        self._last = here
        self._ms = ms

    def close(self, metres: float | None) -> Route:
        if self._closed or not self._points:
            raise ValueError("trail_unavailable")
        self._closed = True
        if math.dist(self._last, self._points[-1]) > 0.025:
            self._points.append(self._last)
        return Route.make(reversed(self._points)).prefix(metres)


def turnarounds(route: Route) -> tuple[float, ...]:
    """Split hairpins at the strongest local change of tangent.

    Use a wider chord to pick up a turn split across neighboring samples.
    Very short end segments can reflect the last localization correction.
    """

    def cosine(a, b, c):
        u, v = (b[0] - a[0], b[1] - a[1]), (c[0] - b[0], c[1] - b[1])
        norm = math.hypot(*u) * math.hypot(*v)
        return (u[0] * v[0] + u[1] * v[1]) / norm if norm > 1e-6 else 1.0

    candidates = []
    for i, s in enumerate(route.distance[1:-1], 1):
        if s < 0.07 or route.length - s < 0.07:
            continue
        a, b, c = route.points[i - 1 : i + 2]
        narrow = cosine(a, b, c)
        wide = cosine(
            route.at(max(0.0, s - 0.24)), b, route.at(min(route.length, s + 0.24))
        )
        if narrow < 0.1 or wide < -0.15:
            value = narrow + 0.25 * wide
            if candidates and s - candidates[-1][0] < 0.30:
                if value < candidates[-1][1]:
                    candidates[-1] = (s, value)
            else:
                candidates.append((s, value))
    return tuple(s for s, _ in candidates)


class Follower:
    """In-place turn and forward motion. No reverse blind driving or shortcuts."""

    def __init__(self, route: Route, start_ms: int):
        self.route = route
        self._last = natural(start_ms)
        self._progress_ms = start_ms
        self._best = 0.0
        self.arc = 0.0
        self.max_deviation = 0.0

        self.turns = turnarounds(route)
        self.passed = 0
        self._holding = False
        self._rest = 0

    def update(
        self, ms: int, pose: Pose, sigma_m: float, *, speed=None, turn=None
    ) -> Proposal:
        if not 0 < natural(ms) - self._last <= 60 or ms - self._progress_ms >= 7600:
            raise ValueError("return_stalled")
        self._last = ms
        here = (pose.x, pose.y)
        path = self.route
        folding = self.passed < len(self.turns)
        start = self.turns[self.passed - 1] if self.passed else 0.0
        stop = self.turns[self.passed] if folding else path.length
        gap, s = path.project(
            here, max(start, self.arc - 0.16), min(stop, self.arc + 0.22)
        )
        self.max_deviation = max(self.max_deviation, gap)
        if not finite(sigma_m) or not 0 <= sigma_m <= 0.065 or gap + 3 * sigma_m > 0.33:
            raise ValueError("return_corridor")
        self.arc = max(s, self.arc)
        if self.arc - self._best >= 0.08:
            self._progress_ms, self._best = ms, self.arc
        remaining = stop - self.arc
        to_end = math.dist(here, path.at(stop))
        if folding and (self._holding or remaining <= 0.09 and to_end <= 0.065):
            if to_end > 0.125 or not finite(speed, turn):
                raise ValueError("turn_feedback")
            self._holding = True
            self._rest = self._rest + 1 if abs(speed) < 0.02 and abs(turn) < 0.04 else 0
            if self._rest >= 5:
                self.passed += 1
                self._holding = False
                self._rest = 0
                self.arc = self._best = stop
                self._progress_ms = ms
            return Proposal(0.0, 0.0, "turn_hold")
        if not folding and remaining <= 0.16 and to_end <= 0.12:
            return Proposal(0.0, 0.0, "settle")
        lookahead = min(stop, self.arc + 0.48)
        target = path.at(lookahead)
        forward, left = pose.local(*target)
        angle = math.atan2(left, forward)
        if abs(angle) > 0.58:
            return Proposal(0.0, clamp(1.6 * angle, 0.72), "turning")
        if math.hypot(forward, left) < 0.03:
            raise ValueError("return_fold")
        v = min(0.48, 1.05 * max(to_end, remaining)) * math.cos(angle) ** 2
        w = clamp(2 * v * left / max(0.03, forward**2 + left**2), 0.82)
        # Check a conservative continuation on the same ordered path.
        for t in (0.20, 0.45):
            ahead = pose.integrate(v, w, t)
            error, _ = path.project(
                (ahead.x, ahead.y), max(start, self.arc - 0.16), lookahead
            )
            if error + 3 * sigma_m > 0.33:
                raise ValueError("return_prediction")
        return Proposal(v, w, "retracing")
