"""Local WGS84 ellipsoid conversion for offline navigation fixtures."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .records import finite, identifier

A = 6378137.0
F = 1 / 298.257223563
E2 = F * (2 - F)


@dataclass(frozen=True, slots=True)
class Geodetic:
    lat_deg: float
    lon_deg: float
    ellipsoid_m: float
    datum: str = "WGS84"

    def __post_init__(self):
        if (
            self.datum != "WGS84"
            or not finite(self.lat_deg, self.lon_deg, self.ellipsoid_m)
            or abs(self.lat_deg) >= 90
            or abs(self.lon_deg) > 180
            or not -500 <= self.ellipsoid_m <= 10000
        ):
            raise ValueError("unknown datum or coordinate outside fixture bounds")

    def ecef(self):
        phi, lam = map(math.radians, (self.lat_deg, self.lon_deg))
        n = A / math.sqrt(1 - E2 * math.sin(phi) ** 2)
        q = (n + self.ellipsoid_m) * math.cos(phi)
        return (
            q * math.cos(lam),
            q * math.sin(lam),
            (n * (1 - E2) + self.ellipsoid_m) * math.sin(phi),
        )


@dataclass(frozen=True, slots=True)
class Datum:
    origin: Geodetic
    revision: str

    def __post_init__(self):
        identifier(self.revision)

    def from_ll(self, point: Geodetic, revision: str) -> tuple[float, float, float]:
        if self.revision != revision:
            raise ValueError("datum_revision")
        x, y, z = (u - v for u, v in zip(point.ecef(), self.origin.ecef()))
        phi, lam = map(math.radians, (self.origin.lat_deg, self.origin.lon_deg))
        radial = math.cos(lam) * x + math.sin(lam) * y
        east = math.cos(lam) * y - math.sin(lam) * x
        north = math.cos(phi) * z - math.sin(phi) * radial
        up = math.sin(phi) * z + math.cos(phi) * radial
        if math.hypot(east, north, up) > 5000:
            raise ValueError("outside local frame")
        return east, north, up

    def check(
        self,
        control: Geodetic,
        expected_enu: tuple[float, float, float],
        tolerance_m=0.1,
    ):
        if (
            len(expected_enu) != 3
            or not finite(*expected_enu, tolerance_m)
            or not 0 < tolerance_m <= 1
            or math.hypot(*expected_enu[:2]) < 2
        ):
            raise ValueError("independent surveyed control required")
        if math.dist(self.from_ll(control, self.revision), expected_enu) > tolerance_m:
            raise ValueError("survey control mismatch")
