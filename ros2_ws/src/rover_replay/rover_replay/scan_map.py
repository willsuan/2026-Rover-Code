"""An observed obstacle overlay for a bounded, surveyed virtual ENU map.

The prior supplies provisional terrain. A plan through an unobserved cell
never provides local clearance. Every motion decision still needs independent
fresh coverage. New hits can only add to the original hard exclusions.
"""

from __future__ import annotations

import math
import numpy as np

from .geometry import Pose
from .planning import Terrain
from .ranging import ANGLES, Scan, X, Y
from .records import Profile, digest, natural


class ScanMap:
    """Bounded inverse sensor model at 120 ms or slower, using exposure poses."""

    RANGE_M = 6.0
    INTERVAL_MS = 120
    FRESH_MS = 600

    def __init__(self, prior: Terrain, profile: Profile, epoch: int):
        self.prior = prior
        self.profile = profile
        self.epoch = natural(epoch, 1)
        shape = prior.exclusions.shape
        if max(shape) > 512 or not 0.05 <= prior.resolution <= 0.30:
            raise ValueError("map_extent")
        self.score = np.zeros(shape, np.int8)
        self.free_at = np.full(shape, -1, np.int64)
        self._overlay = np.zeros(shape, bool)
        self._last = -1
        self._accepted = -self.INTERVAL_MS
        self._last_key = None
        self.revisions = 0
        self.updates = 0
        self.peak_hits = 0
        self._x = np.arange(shape[1]) * prior.resolution + prior.origin[0]
        self._y = np.arange(shape[0]) * prior.resolution + prior.origin[1]

    def masks(self, now):
        if natural(now) < self._last:
            raise ValueError("map_clock")
        occupied = (self.score > 0) | self.prior.exclusions
        free = (~occupied) & (self.free_at >= 0) & (self.free_at > now - self.FRESH_MS)
        return occupied, free, ~(occupied | free)

    def summary(self, now):
        occupied, free, unknown = self.masks(now)
        return dict(
            updates=self.updates,
            revisions=self.revisions,
            last_capture_ms=self._accepted if self.updates else None,
            occupied=int(occupied.sum()),
            free=int(free.sum()),
            unknown=int(unknown.sum()),
            extra=int(self._overlay.sum()),
            peak_extra=self.peak_hits,
            occupied_sha256=digest(np.packbits(occupied).tobytes()),
        )

    def consume(self, ms: int, scan: Scan, exposure: Pose) -> Terrain | None:
        """Return a new terrain only on a change in the obstacle overlay."""
        stamp = scan.stamp
        if (
            stamp.age(ms, self.epoch) >= self.profile.coverage_ms
            or stamp.error_ms > self.profile.sync_error_ms
        ):
            raise ValueError("map_age")
        if stamp.ms < self._last:
            raise ValueError("reordered_scan")
        d = scan.metres
        if (
            not isinstance(d, np.ndarray)
            or d.shape != X.shape
            or d.dtype not in (np.float32, np.float64)
            or not np.isfinite(d).all()
            or d.min() <= 0
            or d.max() > 8.0
        ):
            raise ValueError("invalid_scan")
        key = (stamp.error_ms, d.dtype.str, d.tobytes())
        if stamp.ms == self._last:
            if key != self._last_key:
                raise ValueError("changed_scan")
            return None
        self._last = stamp.ms
        self._last_key = key
        if stamp.ms - self._accepted < self.INTERVAL_MS:
            return None
        self.prior.cell((exposure.x, exposure.y))
        self._accepted = stamp.ms
        self.updates += 1
        self._integrate(exposure, d, stamp.ms)
        added = (self.score > 0) & ~self.prior.exclusions
        if np.array_equal(added, self._overlay):
            return None
        self._overlay = added
        self.revisions += 1
        self.peak_hits = max(self.peak_hits, int(added.sum()))
        grid = self.prior
        return Terrain(
            grid.elevation,
            grid.exclusions | added,
            grid.resolution,
            grid.origin,
            grid.inflation_m,
            grade_limit_deg=grid.grade_limit_deg,
        )

    def _integrate(self, p, d, ms):
        # Local crop on the fixed grid. Never wrap negative indices at map edges.
        def limits(axis, v):
            a, b = np.searchsorted(axis, (v - self.RANGE_M, v + self.RANGE_M))
            return slice(a, b)

        col = limits(self._x, p.x)
        row = limits(self._y, p.y)
        dx = self._x[col][None, :] - p.x
        dy = self._y[row][:, None] - p.y
        distance = np.hypot(dx, dy)
        lo = np.floor((np.arctan2(dy, dx) - p.yaw) * len(ANGLES) / math.tau).astype(
            np.int32
        ) % len(ANGLES)
        # Both bracketing rays must clear the cell center and half-diagonal.
        # No free update behind a hit. One vote per cell and scan.
        reach = np.minimum(d[lo], d[(lo + 1) % len(ANGLES)])
        clear = distance + self.prior.resolution / math.sqrt(2) + 0.035 < np.minimum(
            reach, self.RANGE_M
        )
        votes = self.score[row, col]
        votes[clear] = np.maximum(-6, votes[clear] - 2)
        self.free_at[row, col][clear] = ms

        # First hit blocks immediately, even in an area of strong previous
        # free evidence. Several new clear scans are needed to remove it.
        hit = d < self.RANGE_M
        c, s = math.cos(p.yaw), math.sin(p.yaw)
        step = self.prior.resolution
        x0, y0 = self.prior.origin
        x = p.x + (c * X[hit] - s * Y[hit]) * d[hit]
        y = p.y + (s * X[hit] + c * Y[hit]) * d[hit]
        i = np.floor((y - y0) / step + 0.5).astype(np.int32)
        j = np.floor((x - x0) / step + 0.5).astype(np.int32)
        inside = (
            (i >= 0) & (j >= 0) & (i < self.score.shape[0]) & (j < self.score.shape[1])
        )
        cells = i[inside], j[inside]
        self.score[cells] = np.clip(self.score[cells] + 5, 5, 10)
        self.free_at[cells] = -1
