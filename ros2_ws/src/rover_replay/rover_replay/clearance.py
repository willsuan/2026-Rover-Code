"""Conservative distance to a vertical axis for the six-wheel placeholder.

Geometry applies to the exact pinned cylinder-tire fixture. It assumes
an exact gravity frame and exact relative observation. No noisy margin,
arm, mast or unmodeled protrusion is included.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from .records import finite

# Sagittal offsets (forward, up) in metres from the placeholder export.
# Each side is pivot, front and middle offsets from the pivot, rear
# offset from rocker. All four joints turn about body +y.
LINKS = (
    ((0.216, -0.140), (0.236, -0.147), (-0.240, -0.141), (-0.479, -0.267)),
    ((0.219, -0.136), (0.237, -0.144), (-0.239, -0.143), (-0.473, -0.276)),
)
AXLES = np.array([0.465, -0.465])
PIVOTS = np.array([0.366, -0.366])
RADIUS = 0.14
WIDTH = 0.045
BAR = 0.025
REACH = np.array(
    [
        max(math.hypot(*d), math.hypot(*a) + max(math.hypot(*b), math.hypot(*c)))
        for a, b, c, d in LINKS
    ]
)
# Enclose the central hull and every permitted payload in one box.
BODY_HALF = np.array([0.44, 0.36, 0.1375])
BODY_Z = 0.0725
EPS = 1.0e-9
THETA = np.arange(64) * (math.tau / 64)
NORMALS = np.column_stack((np.cos(THETA), np.sin(THETA)))
for _x in (AXLES, PIVOTS, REACH, BODY_HALF, THETA, NORMALS):
    _x.flags.writeable = False


@dataclass(frozen=True, slots=True)
class Articulation:
    """Angles in radians, left rocker/bogie then right rocker/bogie."""

    angles: tuple[float, float, float, float]
    error: float

    def __post_init__(self):
        if (
            type(self.angles) is not tuple
            or len(self.angles) != 4
            or not finite(*self.angles, self.error)
            or not 0 <= self.error <= 0.25
            or max(map(abs, self.angles)) > math.pi
        ):
            raise ValueError("articulation")


def rotate(p, angle):
    x, z = p
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * x + s * z, c * z - s * x])


def hubs(joints):
    centers = []
    errors = []
    for i, (a, b, c, d) in enumerate(LINKS):
        r, u = joints.angles[2 * i : 2 * i + 2]
        pivot = rotate(a, r)
        for p in (b, c):
            centers.append(pivot + rotate(p, r + u))
            # A point at radius r travels at most r times the angle error.
            errors.append(joints.error * (math.hypot(*a) + 2 * math.hypot(*p)))
        centers.append(rotate(d, r))
        errors.append(joints.error * math.hypot(*d))
    return np.array(centers), np.array(errors)


def distance_line(q, origins, axis, extent):
    offsets = q - origins
    y = ((offsets @ axis) / (axis @ axis)).clip(-extent, extent)
    v = offsets - y[..., None] * axis
    return np.hypot(v[..., 0], v[..., 1])


def upper_body(q, H):
    # Every point of each segment is inside the hull.
    lines = (
        H[:, 0] * np.array([-0.349, 0.349])[:, None, None]
        + H[:, 2] * np.array([-0.064, 0.01, 0.084])[:, None]
    )
    return float(distance_line(q, lines, H[:, 1], 0.299).min())


class Projection:
    """Bound geometry once, then query each of the three exposures."""

    def __init__(self, horizontal, articulation=None):
        matrix = np.asarray(horizontal, dtype=float)
        if (
            matrix.shape != (3, 3)
            or not np.isfinite(matrix).all()
            or np.max(np.abs(matrix.T @ matrix - np.eye(3))) > 1.0e-10
            or np.linalg.det(matrix) < 0
            or matrix[2, 2] < math.cos(0.35) - EPS
        ):
            raise ValueError("horizontal frame")
        H = matrix[:2].copy()
        self.H = H
        self._points = None
        self._errors = None
        axis = H[:, 1]
        self._axis = axis
        # Each row holds the maximum signed extent of one containing
        # solid in every direction. A finite subset of unit normals can
        # only underestimate the maximum separation.
        loc = NORMALS @ H
        y = loc[:, 1]
        radial = np.hypot(loc[:, 0], loc[:, 2])
        hull = loc[:, 2] * BODY_Z + np.abs(loc) @ BODY_HALF
        bars = PIVOTS[:, None] * y + REACH[:, None] * radial + BAR
        wheels = (
            AXLES[:, None] * y + (REACH[:, None] + RADIUS) * radial + WIDTH * abs(y)
        )
        self._outer = np.vstack([hull, bars, wheels])
        self._tighter = None
        if articulation is not None:
            if type(articulation) is not Articulation:
                raise ValueError("joint samples")
            xz, err = hubs(articulation)
            centers = xz @ H[:, [0, 2]].T + np.repeat(AXLES, 3)[:, None] * axis
            # Changes in the wheel spin cannot change these cylinders.
            known = (
                centers @ NORMALS.T + RADIUS * radial + WIDTH * abs(y) + err[:, None]
            )
            self._tighter = np.vstack([hull, bars, known])
            self._points = centers[:, None, :] + RADIUS * (NORMALS @ H[:, [0, 2]].T)
            self._errors = err

    def bounds(self, xy):
        q = np.asarray(xy, dtype=float)
        if q.shape != (2,) or not np.isfinite(q).all() or np.max(abs(q)) > 20:
            raise ValueError("axis position")

        def separation(envelopes):
            return float(np.max(t - envelopes, axis=1).min())

        t = NORMALS @ q
        lo = separation(self._outer)
        hi = upper_body(q, self.H)
        # Preserve the older all-angles pivot witness even where a
        # coarsely sampled normal falls short of its radial direction.
        d = q - PIVOTS[:, None] * self._axis
        old = min(math.hypot(*q) - 0.62, float(np.hypot(d[:, 0], d[:, 1]).min()) - 0.71)
        lo = max(old, lo)
        if self._tighter is not None:
            lo = max(lo, separation(self._tighter))
            rim = distance_line(q, self._points, self._axis, WIDTH)
            hi = min(hi, float(np.min(rim.min(axis=1) + self._errors)))
        if lo > hi + EPS:
            raise ValueError("empty support interval")
        return max(0.0, lo - EPS), hi + EPS
