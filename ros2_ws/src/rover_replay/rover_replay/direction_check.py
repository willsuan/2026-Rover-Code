"""Direction review while the first sign of the demand remains unambiguous."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from . import polarity as basic
from .local_motion import LOCATIONS, RADIUS_M

LIMIT = 0.08


def _opposite(small, large, rim):
    return ((small >= 0) & (large >= LIMIT) & (rim < -LIMIT)) | (
        (large <= 0) & (small <= -LIMIT) & (rim > LIMIT)
    )


def compare(layout, u, rates):
    z = basic.compare(layout, u, rates)
    if not LOCATIONS[layout]:
        return z, np.zeros_like(z.motion)
    low = np.minimum.accumulate(u, axis=1)
    high = np.maximum.accumulate(u, axis=1)
    rim = rates.astype(float).reshape(*u.shape, -1).mean(3) * RADIUS_M
    return z, _opposite(low.astype(float), high.astype(float), rim)


@dataclass(frozen=True, slots=True)
class Flag:
    observation: basic.Alarm
    onset: tuple[bool, bool]
    first: int | None

    @property
    def conflict(self):
        return self.first is not None


class Monitor:
    def __init__(self, layout):
        self._basic = basic.Monitor(layout)
        self._low = np.zeros(2)
        self._high = np.zeros(2)
        self._first = None

    def observe(self, index, request, rates):
        z = self._basic.observe(index, request, rates)
        self._low = np.minimum(self._low, request)
        self._high = np.maximum(self._high, request)
        onset = (False, False)
        if rates:
            rim = np.array(rates, dtype=float).reshape(2, -1).mean(1) * RADIUS_M
            onset = tuple(_opposite(self._low, self._high, rim).tolist())
        if self._first is None and (any(z.peer) or any(z.command) or any(onset)):
            self._first = index
        return Flag(z, onset, self._first)
