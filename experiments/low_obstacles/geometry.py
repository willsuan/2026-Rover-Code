"""Estimate clearance evidence in a common, measured table frame.

The two input frames are gravity-referenced calibrated RGB-D observations.
No object labels, scene IDs or simulator pose enter feature construction.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from grip_depth import active, clearance

PITCH = 0.004
HEIGHT = 32
WIDTH = 44
CHANNELS = 8
# Centers of bins in the measured tool frame.
Y, X = np.mgrid[:HEIGHT, :WIDTH].astype(float)
X = (X - WIDTH / 2 + 0.5) * PITCH
Y = (Y - HEIGHT / 2 + 0.5) * PITCH
LIMITS = (0.028, 0.021, 0.050)


@dataclass(frozen=True)
class Basis:
    x: float
    y: float
    angle: float

    @property
    def point(self):
        return self.x, self.y

    def coordinates(self, x, y):
        c, s = math.cos(self.angle), math.sin(self.angle)
        return c * (x - self.x) + s * (y - self.y), c * (y - self.y) - s * (x - self.x)

    def table(self, u, v):
        c, s = math.cos(self.angle), math.sin(self.angle)
        return self.x + c * u - s * v, self.y + s * u + c * v

    def cells(self, reading):
        # Transform the grid to the actual measured candidate, which may be
        # displaced and rotated relative to the registration.
        x, y = self.table(X, Y)
        return Basis(*reading.point[:2], reading.angle).coordinates(x, y)


def reference(pair):
    if len(pair) != 2 or {v.index for v in pair} != {0, 1}:
        raise ValueError("two distinct observations")
    a, b = map(active._reading, sorted(pair, key=lambda v: v.index))
    t = math.remainder(b.angle - a.angle, math.tau)
    angle = a.angle + 0.5 * t
    dx, dy = np.subtract(b.point[:2], a.point[:2])
    if (
        abs(t) > 0.11
        or abs(math.cos(angle) * dy - math.sin(angle) * dx) > 0.0075
        or math.hypot(dx, dy) > 0.035
    ):
        raise ValueError("tool registration")
    return Basis(float(a.point[0] + dx * 0.5), float(a.point[1] + dy * 0.5), angle)


def raster(points, basis):
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("bad cloud")
    x, y, z = points.astype(float).T
    a, b = basis.coordinates(x + 0.5, y + 0.083)
    # Estimate a view-wide offset from the field outside the work strip.
    far = (np.abs(b) > 0.085) & (np.abs(z) < 0.012)
    if far.sum() < 128:
        raise ValueError("insufficient background")
    floor = np.median(z[far])
    if abs(floor) > 0.004:
        raise ValueError("inconsistent support plane")
    z = z - floor
    u = np.floor(a / PITCH + WIDTH / 2).astype(int)
    v = np.floor(b / PITCH + HEIGHT / 2).astype(int)
    ok = (u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT)
    ids = u[ok] + WIDTH * v[ok]
    z = z[ok]

    def sum_bins(w=None):
        return np.bincount(ids, weights=w, minlength=WIDTH * HEIGHT)

    count = sum_bins()
    n = np.maximum(1, count)
    h = np.clip(z * 100.0, -1.5, 5.0)
    mx = np.full(len(n), -2.0)
    np.maximum.at(mx, ids, h)
    mx[count == 0] = 0.0
    mean = sum_bins(h) / n
    sigma = np.sqrt(np.maximum(0.0, sum_bins(h**2) / n - mean**2))
    # One channel counts returns, so an unsupported cell is distinct from
    # a low return. Retain the views separately for a consistency check.
    out = np.stack(
        (
            count,
            mean,
            mx,
            sigma,
            sum_bins(z > 0.004) / n,
            sum_bins(z > 0.009) / n,
            sum_bins(z > 0.020) / n,
            sum_bins(np.clip(z * 100.0, -0.8, 1.6)) / n,
        )
    )
    return out.reshape(CHANNELS, HEIGHT, WIDTH).astype("f4")


def measure(pair):
    frame = reference(pair)
    return frame, np.stack([raster(clearance.cloud([v]), frame) for v in pair])


def mask(frame, reading):
    a, b = frame.cells(reading)
    half, inner, outer = LIMITS
    return (np.abs(a) <= half) & (np.abs(b) >= inner) & (np.abs(b) <= outer)


def window(image):
    summed = np.pad(image, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return summed[3:, 3:] - summed[:-3, 3:] - summed[3:, :-3] + summed[:-3, :-3]


def statistic(data, area):
    """Largest local mean excess, normalized for return count and floor noise.

    The ordering statistic is calibrated empirically. Correlation between
    neighboring returns precludes interpreting it as a Gaussian tail.
    """
    if (
        data.shape != (2, CHANNELS, HEIGHT, WIDTH)
        or area.shape != X.shape
        or area.dtype != bool
        or not np.isfinite(data).all()
        or (data[:, 0] < 0.0).any()
    ):
        raise ValueError("invalid evidence")
    counts = data[:, 0].astype(float)
    weight = counts.sum(0)
    h = data[:, 7].astype(float)
    side = (np.abs(Y) >= 0.038) & (weight > 0)
    median = np.median(np.abs(h[(counts > 0) & side[None]])) if side.any() else 0.0
    sigma = max(0.16, 1.48 * float(median))
    total = window((h * counts).sum(0) * area)
    n = window(weight * area)
    # Insufficient visible data must not support the candidate. The inherited
    # 16-bin coverage check still applies independently on raw measured points.
    if (weight[area] > 0).sum() < 0.4 * area.sum() or not (n >= 6).any():
        raise ValueError("missing observed pad area")
    return float(np.max(total[n >= 6] / np.sqrt(n[n >= 6]) / sigma))
