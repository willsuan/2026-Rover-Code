"""C2 reachability and onboard health are separate from the writer link.

Only the disconnected fixture can supply a segment before local authorization.
No external packet, link transition or loss of service can request this mode.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .clock import Stamp
from .geometry import Footprint, Pose
from .records import finite, identifier, natural
from .wire import Source


@dataclass(frozen=True, slots=True)
class Status:
    stamp: Stamp
    c2: bool
    reserve_s: float
    thermal_ok: bool
    stop_path_ok: bool

    def __post_init__(self):
        if (
            not isinstance(self.stamp, Stamp)
            or any(
                type(flag) is not bool
                for flag in (self.c2, self.thermal_ok, self.stop_path_ok)
            )
            or not finite(self.reserve_s)
            or not 0 <= self.reserve_s <= 36000
        ):
            raise ValueError("health_sample")


@dataclass(frozen=True, slots=True)
class Segment:
    run_id: str
    epoch: int
    task: str
    generation: int
    target: tuple[float, float]
    bounds: tuple[float, float, float, float]
    limit_ms: int

    def __post_init__(self):
        identifier(self.run_id)
        identifier(self.task)
        natural(self.epoch, 1)
        natural(self.generation, 1)
        natural(self.limit_ms, 0, 30000)
        if 0 < self.limit_ms < 100:
            raise ValueError("segment_time")
        if (
            type(self.bounds) is not tuple
            or len(self.bounds) != 4
            or type(self.target) is not tuple
            or len(self.target) != 2
            or not finite(*self.bounds, *self.target)
        ):
            raise ValueError("segment_geometry")
        x0, y0, x1, y1 = self.bounds
        x, y = self.target
        if not (
            x0 < x < x1 and y0 < y < y1 and 3 < x1 - x0 <= 20 and 3 < y1 - y0 <= 20
        ):
            raise ValueError("segment_geometry")


class Supervision:
    """The onboard trip clock starts at first observed loss and never resets."""

    def __init__(self, run_id, epoch, task, target, contract, segment: Segment | None):
        if (
            type(segment) is not Segment
            or (run_id, epoch, task, tuple(target), contract.generation)
            != (
                segment.run_id,
                segment.epoch,
                segment.task,
                segment.target,
                segment.generation,
            )
            or contract.source != Source.NAV
            or not task.startswith("post-")
        ):
            raise ValueError("segment_binding")
        self.segment = segment
        self.closes = contract.closes
        self.entered = None
        self._previous = None
        self._best = math.inf
        self._progress_by = None
        self._last = -1
        self._reason = ""

    def observe(
        self, ms: int, status: Status | None, pose: Pose, sigma: float, body: Footprint
    ):
        if self._reason:
            raise ValueError(self._reason)
        try:
            return self._observe(ms, status, pose, sigma, body)
        except ValueError as exc:
            self._reason = str(exc) or "supervision"
            raise

    def _observe(self, ms, status, pose, sigma, body):
        if natural(ms) <= self._last or ms >= self.closes:
            raise ValueError("segment_time")
        self._last = ms
        s = self.segment
        if (
            type(status) is not Status
            or status.stamp.age(ms, s.epoch) >= 80
            or status.stamp.ms < status.stamp.error_ms
            or self._previous is not None
            and (
                self._previous.stamp.age(ms, s.epoch) >= 80
                or status.stamp.ms < self._previous.stamp.ms
                or status.stamp.ms == self._previous.stamp.ms
                and status != self._previous
            )
        ):
            raise ValueError("health_age")
        limit = min(status.stamp.expires(80), self.closes)
        if not status.stop_path_ok:
            raise ValueError("local_stop_path")
        if not status.thermal_ok:
            raise ValueError("over_temperature")
        if not finite(sigma) or not 0 <= sigma <= 0.08:
            raise ValueError("segment_uncertainty")
        if self.entered is None and not status.c2:
            if s.limit_ms == 0:
                raise ValueError("c2_required")
            if (
                self._previous is None
                or not self._previous.c2
                or self._previous.stamp.age(ms, s.epoch) >= 80
            ):
                raise ValueError("disconnected_start")
            # Take the earliest possible loss since a positively observed link.
            self.entered = max(
                0, self._previous.stamp.ms - self._previous.stamp.error_ms
            )
        self._previous = status
        until = min(
            self.closes, (self.entered if self.entered is not None else ms) + s.limit_ms
        )
        if (
            status.reserve_s * 1000
            < until - status.stamp.ms + 15000 + status.stamp.error_ms
        ):
            raise ValueError("power_reserve")
        if self.entered is None:
            return limit
        if ms >= until:
            raise ValueError("segment_time")
        # Hypothetical upper bound at a 0.70 m/s command with margin for
        # tracking, latency and uncertain pose. Box applies after reconnect too.
        speed = 0.80
        edge = body.radius + 3 * sigma + speed * 0.16 + speed**2 / (2 * 0.8) + 0.055
        x0, y0, x1, y1 = s.bounds
        if min(pose.x - x0, pose.y - y0, x1 - pose.x, y1 - pose.y) <= edge:
            raise ValueError("segment_area")
        remaining = math.dist((pose.x, pose.y), s.target)
        if self._progress_by is not None and ms >= self._progress_by:
            raise ValueError("segment_progress")
        if remaining + 0.08 < self._best:
            self._best = remaining
            self._progress_by = ms + 7000
        return min(limit, until, self._progress_by)
