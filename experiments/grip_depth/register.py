"""Register a partial T-shaped tool in a calibrated support plane.

A conventional shape fit estimates the reference frame. Recognition still
requires the independent head classifier and directly supported grip pixels.
"""

from __future__ import annotations

from functools import lru_cache
import math
import cv2 as cv
import numpy as np

from .proposal import STEP, U, V, projected, rejected


@lru_cache(maxsize=512)
def _filter(degrees, scale):
    n = 96 // scale
    dy, dx = (np.indices((n, n), np.float32) - 0.5 * (n - 1)) * (STEP * scale)
    angle = math.radians(degrees)
    a, b = math.cos(angle), math.sin(angle)
    along = dx * a - dy * b
    side = np.abs(dx * b + dy * a)
    # Reward a narrow line along the handle and a broad transverse end.
    # The template is symmetric. The learned asymmetric identity is separate.
    grip = (along > -0.169) & (along < 0.024) & (side < 0.012)
    tip = (along > 0.030) & (along < 0.107) & (side < 0.007)
    cross = (along > 0.115) & (along < 0.144) & (side < 0.062)
    clear = (along > -0.158) & (along < 0.088) & (side > 0.023) & (side < 0.044)
    weights = np.zeros_like(dx)
    for region, gain in ((grip, 0.53), (tip, 0.14), (cross, 0.33), (clear, -0.36)):
        weights[region] = gain / max(1, np.count_nonzero(region))
    return weights


def align(raster):
    if (
        raster.dtype != np.float32
        or raster.shape != (160, 160)
        or not np.isfinite(raster).all()
    ):
        raise ValueError("registration_raster")
    half = cv.resize(raster, (80, 80), interpolation=cv.INTER_AREA)

    def response(image, degrees, scale):
        heat = cv.matchTemplate(image, _filter(degrees % 360, scale), cv.TM_CCORR)
        _, strength, _, (x, y) = cv.minMaxLoc(heat)
        return strength, degrees, x, y

    coarse = max(response(half, a, 2) for a in range(0, 360, 10))
    if coarse[0] < 0.32:
        return None
    _, angle, x, y = coarse
    r0, c0 = max(0, y * 2 - 7), max(0, x * 2 - 7)
    window = raster[r0 : 2 * y + 103, c0 : 2 * x + 103]
    strength, degrees, col, row = max(
        response(window, i, 1) for i in range(angle - 7, angle + 8)
    )
    if strength < 0.44:
        return None
    origin = np.array([(c0 + col - 32) * STEP, (32 - r0 - row) * STEP, 0.0])
    yaw = math.radians(degrees)
    return origin, yaw, strength


def register(view, rig):
    """Assume a level, surveyed table, a fixed work area and known shaft size."""
    z, f = view.depth, view.focal
    if (
        z.shape != (160, 160)
        or z.dtype != np.float32
        or view.rgb.shape != (160, 160, 3)
        or view.rgb.dtype != np.uint8
        or not 100 <= f <= 300
    ):
        raise ValueError("input calibration")
    r = rig.rotation
    if (
        r.shape != (3, 3)
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-7, rtol=0.0)
        or np.linalg.det(r) < 0.99999
        or rig.translation.shape != (3,)
        or not np.isfinite(rig.translation).all()
        or np.linalg.norm(rig.translation[:2]) > 0.08
        or not 0.50 <= rig.depth_at_origin <= 0.92
        or r[2, 2] > -0.70
    ):
        raise ValueError("table calibration")
    valid = np.isfinite(z) & (z > 0.2) & (z < 3.0)
    height = np.where(valid, z, 0.0) * (
        (U * r[0, 2] + V * r[1, 2]) / f + r[2, 2]
    ) - float(rig.translation @ r[:, 2])
    height[~valid] = 0
    stable = valid & (np.abs(height) < 0.014)
    if (
        np.count_nonzero(stable) < 0.44 * z.size
        or abs(np.median(height[stable])) > 0.004
    ):
        return rejected("support_plane")
    # Register rays on a plane through the nominal top surface. Occluded or
    # invalid pixels carry no occupancy. The model never receives an idealized mask.
    u, v = U * STEP, -V * STEP

    def camera(i):
        return r[i, 0] * u + r[i, 1] * v + 0.032 * r[i, 2] + rig.translation[i]

    depth = camera(2)
    px = (79.5 + f * camera(0) / depth).astype(np.float32)
    py = (79.5 + f * camera(1) / depth).astype(np.float32)
    raised = ((height > 0.013) & (height < 0.058)).astype(np.float32)
    score = cv.remap(raised, px, py, cv.INTER_LINEAR)
    matched = align(score)
    if matched is None:
        return rejected("shaft_support")
    center, angle, _ = matched
    axis = np.array([math.cos(angle), math.sin(angle), 0.0])
    side = np.array([axis[1], -axis[0], 0.0])
    ref = r @ (center - 0.175 * axis + [0.0, 0.0, 0.032]) + rig.translation
    return projected(view, r @ axis, r @ side, ref, height, valid)
