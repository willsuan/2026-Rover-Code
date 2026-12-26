"""Marker-independent pose search in two measured axial depth windows."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, pi, sin
import numpy as np
import cv2 as cv
from grip_depth import pair_review

SIDE = 301
RES = 2.0
MID = (SIDE - 1) / 2
HALF = 28
BAND = 2 * HALF + 1
GRID = np.arange(-HALF, HALF + 1) * RES
LOCAL_X, LOCAL_Y = np.meshgrid(GRID, GRID)
TABLE_TO_RECEIVER_MM = np.array([-10.0, -209.0])
# The visible silhouette begins at a 14 mm height threshold. Project it
# halfway to the 32 mm handle top to reduce displacement from visible walls.
THRESHOLD_MM = 14.0
SILHOUETTE_MM = 0.5 * (THRESHOLD_MM + 32.0)
TEMPLATE = (
    (-95, -16, 95, 16, 1.0),
    (95, -9, 169.5, 9, 0.75),
    (169.5, -97, 224.5, 73, 0.45),
)
MASS = sum((x1 - x0) * (y1 - y0) * w for x0, y0, x1, y1, w in TEMPLATE) / (RES * RES)
ANGLES = np.deg2rad(np.arange(-180, 180, 4))
FINE = np.deg2rad(np.arange(-3, 3.01, 0.5))


@dataclass(frozen=True)
class Map:
    signal: np.ndarray
    support: np.ndarray
    samples: np.ndarray


def plane(camera, z, projection_mm=SILHOUETTE_MM):
    """Unproject height evidence and keep directly observed camera rays."""
    if (
        z.shape != (5, 160, 160)
        or z.dtype != np.float32
        or np.any(z <= 0)
        or np.isinf(z).any()
    ):
        raise ValueError("invalid post-release range")
    _, _, f, rig = pair_review.geometry(camera)
    if (
        not np.allclose(rig.rotation @ rig.rotation.T, np.eye(3), atol=1e-6, rtol=0)
        or np.linalg.det(rig.rotation) < 0
    ):
        raise ValueError("nonrigid rotation")
    origin = -rig.rotation.T @ rig.translation
    v, u = np.indices((160, 160))
    directions = (
        np.stack(((u - 79.5) / f, (v - 79.5) / f, np.ones_like(v)), axis=-1)
        @ rig.rotation
    )
    if not 0.25 < origin[2] < 2 or np.max(directions[..., 2]) >= -0.1:
        raise ValueError("incompatible support plane")
    keep = np.isfinite(z).sum(0) >= 2
    height = np.zeros((160, 160), np.float32)
    if np.any(keep):
        measured = np.nanmedian(z[:, keep], axis=0)
        height[keep] = 1000 * (origin[2] + directions[keep, 2] * measured)
    keep &= (height >= -32) & (height <= 52)
    strength = np.where(keep, np.clip((height - THRESHOLD_MM) / 7, -1, 1), 0).astype(
        np.float32
    )
    slope = directions[keep, :2] / directions[keep, 2:]
    xy0 = (
        origin[:2] * 1000
        - TABLE_TO_RECEIVER_MM
        + (THRESHOLD_MM - origin[2] * 1000) * slope
    )
    samples = np.column_stack((xy0, slope, strength[keep]))
    j, i = np.indices((SIDE, SIDE), dtype=np.float32)
    xy = (np.stack((i, j), axis=-1) - MID) * RES + TABLE_TO_RECEIVER_MM
    xyz = np.dstack((xy, np.full((SIDE, SIDE), projection_mm)))
    proj = xyz @ rig.rotation.T + rig.translation * 1000
    if np.min(proj[..., 2]) <= 100:
        raise ValueError("unsupported receiving crop")
    uv = (79.5 + f * proj[..., :2] / proj[..., 2:]).astype(np.float32)

    def remap(a):
        return cv.remap(a, uv, None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT)

    return Map(remap(strength), remap(keep.astype(np.float32)), samples)


def rotate(theta):
    c, s = cos(theta), sin(theta)
    return np.array([[c, -s], [s, c]])


def evaluate(signal, angle):
    """Integrate each rotated template at 3,249 translations in one pass."""
    axes = rotate(angle)
    transform = np.column_stack((axes, MID * (1 - axes.sum(axis=1))))
    aligned = cv.warpAffine(
        signal, transform, (SIDE, SIDE), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    )
    integral = cv.integral(aligned, sdepth=cv.CV_32F)

    def window(x, y):
        return cv.getRectSubPix(
            integral, (BAND, BAND), (MID + 0.5 + x / RES, MID + 0.5 + y / RES)
        )

    scores = np.zeros((BAND, BAND), np.float32)
    for x0, y0, x1, y1, weight in TEMPLATE:
        scores += weight * (
            (window(x1, y1) - window(x1, y0)) - (window(x0, y1) - window(x0, y0))
        )
    return scores / MASS


def subpixel(center, left, right):
    curve = float(2 * center - left - right)
    return (
        float(np.clip(0.5 * (right - left) / curve, -0.5, 0.5)) if curve > 1e-6 else 0.0
    )


def region(grid, xy, theta):
    x = np.arange(-86, 87, 4)
    middle = np.arange(-10, 11, 4)
    outer = np.arange(26, 43, 4)

    def sample(side):
        xx, yy = np.meshgrid(x, side)
        world = np.stack((xx, yy), -1) @ rotate(theta).T + xy
        uv = (MID + world / RES).astype(np.float32)
        mask = cv.remap(grid.support, uv, None, cv.INTER_LINEAR)
        q = cv.remap(grid.signal, uv, None, cv.INTER_LINEAR)
        return float(mask.mean()), float(q.sum() / max(mask.sum(), 1.0))

    h, foreground = sample(middle)
    b, side = sample(np.r_[-outer, outer])
    return h, b, foreground, -side


@dataclass(frozen=True)
class Fit:
    xy_mm: tuple[float, float]
    yaw_rad: float
    score: float
    gap: float
    handle: float
    surround: float
    foreground: float
    background: float
    edge: bool


def solve(grid):
    """The target marker and pre-grip predictions do not enter the search."""
    if (
        grid.signal.shape != (SIDE, SIDE)
        or grid.support.shape != (SIDE, SIDE)
        or not np.isfinite(grid.signal).all()
        or not np.isfinite(grid.support).all()
        or np.any(abs(grid.signal) > grid.support + 1e-5)
        or np.any(grid.support > 1.0001)
    ):
        raise ValueError("broken occupancy map")
    if float(grid.support.mean()) < 0.03 or np.count_nonzero(grid.signal > 0.35) < 180:
        return None
    coarse = np.stack([evaluate(grid.signal, q) for q in ANGLES])
    j = int(coarse.reshape(len(ANGLES), -1).max(axis=1).argmax())
    angles = ANGLES[j] + FINE
    fine = np.stack([evaluate(grid.signal, q) for q in angles])
    k, y, x = np.unravel_index(fine.argmax(), fine.shape)
    theta = float(angles[k])
    score = float(fine[k, y, x])
    dx = (
        subpixel(score, fine[k, y, x - 1], fine[k, y, x + 1])
        if 0 < x < BAND - 1
        else 0.0
    )
    dy = (
        subpixel(score, fine[k, y - 1, x], fine[k, y + 1, x])
        if 0 < y < BAND - 1
        else 0.0
    )
    xy = rotate(theta) @ np.array([GRID[x] + RES * dx, GRID[y] + RES * dy])
    alternate = -float("inf")
    for q, s in zip(ANGLES, coarse, strict=True):
        a, b = rotate(q).T @ xy
        distance = (LOCAL_X - a) ** 2 + (LOCAL_Y - b) ** 2
        alternate = max(alternate, float(s[distance >= 8**2].max()))
    return Fit(
        tuple(map(float, xy)),
        float((theta + pi) % (2 * pi) - pi),
        score,
        score - alternate,
        *region(grid, xy, theta),
        bool(x == 0 or y == 0 or x == BAND - 1 or y == BAND - 1 or hypot(*xy) > 51),
    )


def maps(cameras, z, projection_mm=SILHOUETTE_MM):
    if len(cameras) != 2 or z.shape != (2, 5, 160, 160):
        raise ValueError("expected two independent depth windows")
    a, b = (
        plane(camera, frames, projection_mm)
        for camera, frames in zip(cameras, z, strict=True)
    )
    return (
        a,
        b,
        Map(
            0.5 * (a.signal + b.signal),
            0.5 * (a.support + b.support),
            np.concatenate((a.samples, b.samples)),
        ),
    )
