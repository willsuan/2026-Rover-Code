"""Measure one disparity image and project two height hypotheses into it."""

from __future__ import annotations
from functools import lru_cache

import numpy as np
from hazard_map import features as F, predict as P
from terrain_forecast import preview as G, sensor as S

LAYERS = (0.5 * P.LIMIT, P.LIMIT)
RAY = slice(9, 11)
CHANNELS = (*F.CHANNELS[:9], "ray_041", "ray_082", *F.CHANNELS[11:])
KINDS = {"measured": "context", "rays": "context", "local": "local"}


@lru_cache(maxsize=1)
def coordinates():
    rows, cols = np.indices(F.PLAN)
    x = G.X_MIN + (cols + 0.5) * G.RES
    y = G.Y_MIN + (rows + 0.5) * G.RES
    q = np.stack([np.stack((x, y, np.full_like(x, h)), axis=-1) for h in LAYERS])
    q.flags.writeable = False
    return q


def pixels(plane):
    """Undo leveling, subtract camera center, then invert the fixed mount."""
    a, b, c = plane
    d = np.sqrt(1 + a * a + b * b)
    vertical = np.array([-a, -b, 1.0]) / d
    ahead = np.array([1.0, 0.0, 0.0]) - vertical[0] * vertical
    ahead /= np.linalg.norm(ahead)
    axes = np.stack((ahead, np.cross(vertical, ahead), vertical))
    body = coordinates() @ axes + (c / d) * vertical
    camera = (body - S.OFFSET) @ S.RIG.rotation()
    x, y, z = np.moveaxis(camera, -1, 0)
    if not np.isfinite(camera).all() or z.min() <= 0.1:
        raise ValueError("invalid plane or back projection")
    k = S.RIG.camera
    return (
        (k.fx * x / z + k.cx - 1.0) / S.STRIDE,
        (k.fy * y / z + k.cy - 1.0) / S.STRIDE,
        S.SCALE / z,
    )


def residuals(disparity, plane):
    """Positive means a nearer surface. Raw values are in sixteenths of a pixel."""
    u, v, expected = pixels(plane)
    row = np.floor(v).astype(np.int32)
    col = np.floor(u).astype(np.int32)
    a, b = u - col, v - row
    result = np.zeros_like(expected)
    # Saturate large disagreements. The floor avoids very large relative
    # changes due to a single quantization step at the furthest cells.
    scale = np.maximum(0.5 * S.MULTIPLIER, 0.085 * expected)
    h, w = S.SHAPE
    for iy, wy in ((row, 1 - b), (row + 1, b)):
        for ix, wx in ((col, 1 - a), (col + 1, a)):
            valid = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
            value = disparity[iy.clip(0, h - 1), ix.clip(0, w - 1)]
            delta = np.clip((value - expected) / scale, -1, 1)
            result += wy * wx * delta * (valid & (value > 0))
    return result.astype("f4")


def patch(disparity):
    if (
        type(disparity) is not np.ndarray
        or disparity.shape != S.SHAPE
        or disparity.dtype != np.uint16
    ):
        raise ValueError("one disparity image required")
    preview = G.preview(disparity)
    if preview.plane is None:
        return F.Patch(np.zeros(F.SHAPE, "f4"), preview)
    values = F.evidence(
        disparity, disparity > 0, np.zeros_like(disparity), preview.plane
    )
    values[RAY] = residuals(disparity, preview.plane)
    if not np.array_equal(F.measured(values), preview.field[1] > 0):
        raise ValueError("changed camera support")
    return F.Patch(values, preview)


def ablate(layers, kind):
    if kind not in KINDS or layers.shape[-3:] != F.SHAPE:
        raise ValueError("single-view feature shape or arm")
    if kind != "measured":
        return layers
    x = layers.copy()
    x[..., RAY, :, :] = 0
    return x
