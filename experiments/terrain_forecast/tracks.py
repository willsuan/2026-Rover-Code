"""Sample current stereo evidence along six projected, moving wheel tracks."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from rover_dynamics.snapshot import WHEEL_BODIES, read
from .preview import ROWS, COLS, SHAPE, index

FORE = np.array([-0.14, -0.07, 0.0, 0.07, 0.14])
SIDE = np.array([-0.055, 0.0, 0.055])
PATCH = (len(FORE), len(SIDE), 2)


@lru_cache(maxsize=1)
def geometry():
    """Nominal plan-view wheel coordinates at zero suspension deflection."""
    links = read()["links"]

    def center(k):
        if "parent" not in links[k]:
            return np.zeros(3)
        return center(links[k]["parent"]) + links[k]["xyz"]

    points = np.stack([center(k)[:2] for k in WHEEL_BODIES])
    sample = np.stack(np.meshgrid(FORE, SIDE, indexing="ij"), axis=-1)
    out = points[:, None, None, :] + sample[None, :, :, :]
    out.flags.writeable = False
    return out


def positions(path):
    """Use each interval's midpoint from a causal prediction, never ground truth."""
    if (
        path.ndim != 3
        or path.shape[2] != 3
        or path.dtype.kind != "f"
        or not np.isfinite(path).all()
        or not len(path)
        or not path.shape[1]
    ):
        raise ValueError("projected path")
    middle = path * 0.5
    middle[:, 1:] += path[:, :-1] * 0.5
    px, py, theta = [a[:, :, None, None, None] for a in np.moveaxis(middle, -1, 0)]
    u, v = np.moveaxis(geometry(), -1, 0)
    c, s = np.cos(theta), np.sin(theta)
    return px + c * u - s * v, py + s * u + c * v


def sample(field, x, y):
    """Bilinear height weighted by support. Off-grid means unobserved."""
    if (
        field.ndim != 4
        or field.shape[1:] != SHAPE
        or not len(field)
        or field.dtype.kind != "f"
        or not np.isfinite(field).all()
        or np.min(field[:, 1]) < 0
        or np.max(field[:, 1]) > 1
        or x.shape != y.shape
        or len(field) not in (1, len(x))
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid preview or coordinates")
    data = field.reshape(len(field), 2, -1)
    col, row = index(x, y)
    col = np.clip(col, -2, COLS + 1)
    row = np.clip(row, -2, ROWS + 1)
    i, j = np.floor(col).astype(np.int32), np.floor(row).astype(np.int32)
    dx, dy = col - i, row - j
    batch = np.arange(len(field)).reshape(len(field), *([1] * (x.ndim - 1)))
    total = np.zeros(x.shape)
    height = np.zeros(x.shape)
    for di, dj, f in (
        (0, 0, (1 - dx) * (1 - dy)),
        (0, 1, (1 - dx) * dy),
        (1, 0, dx * (1 - dy)),
        (1, 1, dx * dy),
    ):
        a, b = i + di, j + dj
        valid = (a >= 0) & (a < COLS) & (b >= 0) & (b < ROWS)
        addresses = np.where(valid, b * COLS + a, 0)
        weight = f * valid * data[batch, 1, addresses]
        total += weight
        height += weight * data[batch, 0, addresses]
    observed = total >= 0.15
    h = np.divide(height, total, out=np.zeros_like(height), where=observed)
    return np.stack((h, np.where(observed, np.minimum(total, 1), 0.0)), axis=-1).astype(
        "f4"
    )


def tracks(field, path):
    return sample(field, *positions(path))
