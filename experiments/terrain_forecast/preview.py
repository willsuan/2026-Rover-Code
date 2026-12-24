"""Local height observations estimated from disparity alone.

The world frame and contact geometry are deliberately absent. Missing
measurements keep their own channel through projection and model sampling.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .sensor import RIG, OFFSET, rays, depth_m

# Image row increases toward body left, column toward body forward.
ROWS = 48
COLS = 52
RES = 0.05
X_MIN = 0.50
Y_MIN = -0.5 * ROWS * RES
SHAPE = (2, ROWS, COLS)


@dataclass(frozen=True)
class Preview:
    field: np.ndarray  # metres relative to fitted plane, observation weight
    plane: tuple[float, float, float] | None
    points: int
    reason: str


def unknown(reason, n):
    return Preview(np.zeros(SHAPE, np.float32), None, n, reason)


@lru_cache(maxsize=1)
def directions():
    legs = np.einsum("ij,uvj->uvi", RIG.rotation(), rays())
    legs.flags.writeable = False
    return legs


def estimate(points, z):
    """Robust local plane z_body = a*x + b*y + c, in the placeholder rig."""
    n = len(points)
    if n < 500:
        return None
    m = np.column_stack((points[:, :2], np.ones(n)))
    # Axial depth noise increases quadratically with range. The 20 mm
    # floor allows for a small misalignment of the initial plane.
    tolerance = 0.020 + 0.004 * z**2
    base = np.maximum(0.15, 1 / (1 + 0.35 * z**2))
    w = base
    for _ in range(5):
        weighted = m.T * w
        lhs = np.einsum("in,nj->ij", weighted, m)
        if np.linalg.cond(lhs) > 1200:
            return None
        rhs = np.einsum("in,n->i", weighted, points[:, 2])
        beta = np.linalg.solve(lhs, rhs)
        residual = points[:, 2] - np.einsum("ni,i->n", m, beta)
        w = base / (1 + (residual / tolerance) ** 2) ** 2
    if (
        np.hypot(*beta[:2]) > 0.25
        or not -0.6 < beta[2] < -0.25
        or np.mean(abs(residual) < tolerance) < 0.44
    ):
        return None
    return beta


def index(x, y):
    """Continuous cell coordinates, with zero at the first centre."""
    return (x - X_MIN) / RES - 0.5, (y - Y_MIN) / RES - 0.5


def rasterize(x, y, h):
    col = np.floor((x - X_MIN) / RES).astype(np.int64)
    row = np.floor((y - Y_MIN) / RES).astype(np.int64)
    valid = (col >= 0) & (row >= 0) & (col < COLS) & (row < ROWS) & (abs(h) < 0.24)
    addr = row[valid] * COLS + col[valid]
    height = h[valid]
    # A cell median tolerates isolated foreground speckle without
    # propagating point estimates across an unobserved cell.
    count = np.bincount(addr, minlength=ROWS * COLS)
    field = np.zeros((2, ROWS * COLS), dtype=np.float32)
    keep = count >= 2
    if keep.any():
        end = np.cumsum(count)[keep]
        n = count[keep]
        ordered = height[np.lexsort((height, addr))]
        lower = ordered[end - 1 - n // 2]
        upper = ordered[end - (n + 1) // 2]
        field[0, keep] = 0.5 * (lower + upper)
        field[1, keep] = np.minimum(1.0, n / 6.0)
    return field.reshape(SHAPE)


def preview(disparity):
    z = depth_m(disparity)
    p = OFFSET + directions() * z[:, :, None]
    # Geometric exclusion in the sensor frame. No renderer object IDs.
    select = (
        (p[:, :, 0] > 0.61)
        & (p[:, :, 0] < 3.25)
        & (np.abs(p[:, :, 1]) < 1.48)
        & (p[:, :, 2] > -0.74)
        & (p[:, :, 2] < -0.08)
    )
    xyz = p[select]
    beta = estimate(xyz, z[select])
    n = len(xyz)
    if beta is None:
        return unknown("insufficient_ground", n)
    a, b, c = beta
    length = np.sqrt(1.0 + a * a + b * b)
    normal = np.array([-a, -b, 1]) / length
    forward = np.array([1.0, 0.0, 0.0]) - normal[0] * normal
    forward /= np.linalg.norm(forward)
    left = np.cross(normal, forward)
    # Horizontal origin is the projection of the body origin, with the
    # camera pose expressed relative to it prior to leveling.
    x, y, height = np.einsum("ij,nj->in", np.stack((forward, left, normal)), xyz)
    field = rasterize(x, y, height - c / length)
    if (field[1] > 0).sum() < 110:
        return unknown("sparse_view", n)
    return Preview(field, tuple(map(float, beta)), n, "")
