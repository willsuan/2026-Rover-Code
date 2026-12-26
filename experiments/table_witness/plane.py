"""Independent check for out-of-plane error on an assumed flat bench."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import numpy as np
from grip_depth.pair_review import geometry

from .measure import DISK_MM

SECTORS = 12
PIXELS = 800
PER_SECTOR = 30


@dataclass(frozen=True)
class Plane:
    reason: str
    pixels: int
    min_sector: int
    center_mm: float | None = None
    edge_mm: float | None = None
    rms_mm: float | None = None


def geometry_grid(camera):
    _, _, f, rig = geometry(camera)
    v, u = np.indices((160, 160), dtype=float)
    rays = (
        np.stack(((u - 79.5) / f, (v - 79.5) / f, np.ones_like(v)), axis=2)
        @ rig.rotation
    )
    origin = -rig.rotation.T @ rig.translation
    if origin[2] <= 0 or rays[..., 2].max() >= -0.1:
        raise ValueError("unsupported table angle")
    xy = origin[:2] - origin[2] * rays[..., :2] / rays[..., 2:]
    return origin[2], xy * 1000.0, rays[..., 2]


def inspect(camera, frames):
    if frames.shape != (5, 160, 160) or frames.dtype != np.float32:
        raise ValueError("use the five original axial depth images")
    if np.any(frames <= 0) or np.isinf(frames).any():
        raise ValueError("invalid range")
    origin, xy, projection = geometry_grid(camera)
    # Projecting the *ray* onto the reported plane gives fixed regressors.
    # Using measured range for the predictors would correlate them with noise.
    radius = np.linalg.norm(xy, axis=2)
    valid = (radius >= 160.0) & (radius <= DISK_MM) & (np.isfinite(frames).sum(0) >= 3)
    observed = xy[valid]
    z = np.nanmedian(frames[:, valid], axis=0)
    heights = (origin + projection[valid] * z) * 1000
    keep = np.abs(heights) < 30
    x, y = observed[keep].T
    values = heights[keep]
    sectors = np.floor(np.arctan2(y, x) * SECTORS / (2 * np.pi)).astype(int) % SECTORS
    minimum = int(np.bincount(sectors, minlength=SECTORS).min())
    if len(x) < PIXELS or minimum < PER_SECTOR:
        return Plane("insufficient_support", len(x), minimum)
    basis = np.column_stack((np.ones_like(x), x / DISK_MM, y / DISK_MM))
    weight = np.ones(len(x))
    for _ in range(4):
        weighted = basis.T * weight
        coeff = np.linalg.solve(weighted @ basis, weighted @ values)
        errors = values - basis @ coeff
        # Bound the influence of elevated tool or clutter points.
        scale = max(1.0, 1.4826 * float(np.median(abs(errors))))
        weight = np.minimum(1.0, 1.5 * scale / np.maximum(abs(errors), 1e-6))
    center = float(coeff[0])
    edge = hypot(*coeff[1:])
    reason = "height" if abs(center) > 4.0 else "tilt" if edge > 2.0 else "consistent"
    return Plane(
        reason, len(x), minimum, center, edge, float(np.sqrt(np.mean(errors**2)))
    )


def check(cameras, ranges):
    if len(cameras) != 2 or ranges.shape != (2, 5, 160, 160):
        raise ValueError("need both five-frame depth windows")
    return tuple(inspect(c, v) for c, v in zip(cameras, ranges, strict=True))


def passed(planes):
    return len(planes) == 2 and all(v.reason == "consistent" for v in planes)
