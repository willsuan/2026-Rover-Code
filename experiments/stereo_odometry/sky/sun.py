"""Topocentric solar directions for the outdoor replay.

Approximate NOAA fractional-year equations, east positive and UTC.
This is an independent geometric input, never a surveyed vehicle position.
"""

from __future__ import annotations

from calendar import isleap
from dataclasses import dataclass
from datetime import datetime, timezone
from math import sin, cos, pi, radians, isfinite

import numpy as np


@dataclass(frozen=True)
class Site:
    latitude: float
    longitude: float

    def __post_init__(self):
        if any(
            type(a) not in (float, int) or not isfinite(a) or abs(a) > lim
            for a, lim in ((self.latitude, 90), (self.longitude, 180))
        ):
            raise ValueError("invalid site")

    def direction(self, time_us: int):
        if type(time_us) is not int or not 0 <= time_us < 4102444800_000000:
            raise ValueError("UTC microseconds from 1970 through 2099")
        seconds, remainder = divmod(time_us, 1_000_000)
        now = datetime.fromtimestamp(seconds, timezone.utc)
        days = 366 if isleap(now.year) else 365
        mins = 60 * now.hour + now.minute + (now.second + remainder * 1.0e-6) / 60
        angle = (2 * pi / days) * (now.timetuple().tm_yday - 1 + mins / 1440 - 0.5)
        c, s = cos(angle), sin(angle)
        c2, s2 = cos(2 * angle), sin(2 * angle)
        eq = 229.18 * (
            0.000075 + 0.001868 * c - 0.032077 * s - 0.014615 * c2 - 0.040849 * s2
        )
        dec = (
            0.006918
            - 0.399912 * c
            + 0.070257 * s
            - 0.006758 * c2
            + 0.000907 * s2
            - 0.002697 * cos(3 * angle)
            + 0.00148 * sin(3 * angle)
        )
        h = radians((mins + eq) / 4 + self.longitude - 180)
        lat = radians(self.latitude)
        horizontal = cos(dec) * cos(h)
        return np.asarray(
            [
                -cos(dec) * sin(h),
                cos(lat) * sin(dec) - sin(lat) * horizontal,
                sin(lat) * sin(dec) + cos(lat) * horizontal,
            ]
        )


DEVON = Site(75 + 22 / 60, -89 - 41 / 60)
