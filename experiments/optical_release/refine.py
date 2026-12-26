"""Fit the outer silhouette of three known solids against measured foreground."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
import numpy as np

from .pose import THRESHOLD_MM, rotate

# Axis, outward sign, boundary, usable span along the orthogonal coordinate,
# upper surface, width sensitivity. Omit internal boundaries and joins.
EDGES = (
    (0, -1, -95, -10, 10, 32, 0),
    (1, -1, -16, -87, 87, 32, 1),
    (1, 1, 16, -87, 87, 32, 1),
    (1, -1, -9, 105, 159, 23, 0),
    (1, 1, 9, 105, 159, 23, 0),
    (0, -1, 169.5, -88, -24, 37, 0),
    (0, -1, 169.5, 24, 64, 37, 0),
    (0, 1, 224.5, -88, 64, 37, 0),
    (1, -1, -97, 179, 216, 37, 0),
    (1, 1, 73, 179, 216, 37, 0),
)


@dataclass(frozen=True)
class Result:
    xy_mm: tuple
    yaw_rad: float
    width_mm: float
    rays: int
    scale: float
    shift_mm: float


def residual(samples, x):
    """Linearize signed silhouette distances in millimetres in the local frame.

    A side edge can be seen anywhere between the threshold and the top surface.
    On a given ray the smallest outward distance occurs at one of those heights.
    Use that endpoint and differentiate with respect to center, yaw and width.
    """
    axes = rotate(x[2] / 100)
    base = (samples[:, :2] - x[:2]) @ axes
    slope = samples[:, 2:4] @ axes
    rows = []
    for axis, sign, bound, a, b, top, adapt in EDGES:
        dz = np.where(sign * slope[:, axis] < 0, top - THRESHOLD_MM, 0)
        distance = sign * (
            base[:, axis] + dz * slope[:, axis] - bound
        ) - adapt * 0.5 * (x[3] - 32)
        along = base[:, 1 - axis] + dz * slope[:, 1 - axis]
        use = (abs(distance) < 9) & (along >= a) & (along <= b)
        n = use.sum()
        if n:
            block = np.empty((n, 6))
            block[:, :2] = -sign * axes[:, axis]
            block[:, 2] = (1 - 2 * axis) * sign * along[use] / 100
            block[:, 3] = -0.5 * adapt
            block[:, 4] = distance[use]
            block[:, 5] = samples[use, 4]
            rows.append(block)
    return np.concatenate(rows) if rows else np.zeros((0, 6))


def narrow(samples, x):
    """Restrict the iterations to a conservative band around all relevant faces."""
    axes = rotate(x[2] / 100)
    base = (samples[:, :2] - x[:2]) @ axes
    slope = samples[:, 2:4] @ axes
    subset = np.zeros(len(samples), bool)
    for axis, sign, bound, a, b, top, _ in EDGES:
        dz = np.where(sign * slope[:, axis] < 0, top - THRESHOLD_MM, 0)
        distance = sign * (base[:, axis] + dz * slope[:, axis] - bound)
        along = base[:, 1 - axis] + dz * slope[:, 1 - axis]
        subset |= (abs(distance) < 25) & (along >= a - 17) & (along <= b + 17)
    return samples[subset]


def fit(grid, initial):
    if initial is None or initial.edge:
        return None
    origin = np.array([*initial.xy_mm, initial.yaw_rad * 100, 32.0])
    x = origin.copy()
    measurements = narrow(grid.samples, origin)
    prior = np.diag([0.15, 0.15, 0.15, 0.06])
    for sigma in (3.0, 2.0, 1.5, 1.0, 0.8, 0.7):
        values = residual(measurements, x)
        if len(values) < 45:
            return None
        signal = -np.tanh(values[:, 4] / sigma)
        error = signal - values[:, 5]
        jac = values[:, :4] * (-(1 - signal**2) / sigma)[:, None]
        gram = jac.T @ jac + prior
        step = np.linalg.solve(gram, jac.T @ error + prior @ (x - origin))
        x -= step.clip(-2, 2)
        x[3] = np.clip(x[3], 26, 34)
    shift = np.linalg.norm(x[:2] - origin[:2])
    if not np.isfinite(x).all() or shift > 7 or abs(x[2] - origin[2]) > 7:
        return None
    scale = float(np.sqrt(np.trace(np.linalg.inv(gram)[:2, :2])))
    return Result(
        tuple(map(float, x[:2])),
        float((x[2] / 100 + pi) % (2 * pi) - pi),
        float(x[3]),
        len(values),
        scale,
        float(shift),
    )
