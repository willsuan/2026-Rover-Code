"""Bound a recorded device clock with hardware or round-trip time brackets."""

from __future__ import annotations

from bisect import bisect_right

from .records import natural


_PPM = 1_000_000


class ClockBrackets:
    """Map device ns to an interval of host ns in one uninterrupted epoch.

    Each triple (device, earliest, latest) bounds the simultaneous host time
    of the device event. No symmetric-link assumption is made. Between events
    the host/device rate ratio must stay within 1 ± rate_ppm/1e6. The caller
    must include timestamp quantization and latch uncertainty in the brackets.

    Tighten each anchor with all earlier then all later constraints. At a query
    only its two neighbours are needed. Integer scaled units preserve fractions
    of a nanosecond until the final outward rounding, even for large epochs.
    """

    def __init__(self, epoch: int, anchors, *, rate_ppm: int):
        self.epoch = natural(epoch, 1)
        self.rate_ppm = natural(rate_ppm, 0, 100_000)
        ticks = []
        bounds = []

        def tighten(i, j):
            a, b = bounds[i]
            low, high = self._project(bounds[j], ticks[i] - ticks[j])
            if max(a, low) > min(b, high):
                raise ValueError("inconsistent clock brackets or rate bound")
            bounds[i] = max(a, low), min(b, high)

        for device, earliest, latest in anchors:
            natural(device)
            natural(earliest)
            natural(latest, earliest)
            if ticks and device <= ticks[-1]:
                raise ValueError("clock epoch or order")
            ticks.append(device)
            bounds.append((earliest * _PPM, latest * _PPM))
            if len(bounds) > 1:
                tighten(-1, -2)
        if len(ticks) < 2:
            raise ValueError("at least two clock brackets required")
        for i in range(len(ticks) - 2, -1, -1):
            tighten(i, i + 1)
        self._ticks = tuple(ticks)
        self._bounds = tuple(bounds)

    def _project(self, interval, dt):
        slack = abs(dt) * self.rate_ppm
        base = dt * _PPM
        return interval[0] + base - slack, interval[1] + base + slack

    def interval(self, epoch: int, device_ns: int) -> tuple[int, int]:
        ticks = self._ticks
        if (
            natural(epoch, 1) != self.epoch
            or not ticks[0] <= natural(device_ns) <= ticks[-1]
        ):
            raise ValueError("unqualified clock interval")
        i = bisect_right(ticks, device_ns) - 1
        low, high = self._project(self._bounds[i], device_ns - ticks[i])
        if device_ns != ticks[i]:
            a, b = self._project(self._bounds[i + 1], device_ns - ticks[i + 1])
            low, high = max(a, low), min(b, high)
        return low // _PPM, -(-high // _PPM)
