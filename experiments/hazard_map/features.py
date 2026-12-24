"""Build measured ground features from stationary stereo only.

Each row runs leftward, each column forward, and all counts are explicit.
There is no access to poses, true optics, object masks or simulator geometry.
"""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from terrain_forecast import preview as grid, sensor
from .world import FRAMES

HEIGHT_SCALE = 0.10
PLAN = grid.SHAPE[1:]
CELLS = grid.ROWS * grid.COLS
CHANNELS = (
    "median",
    "lower",
    "upper",
    "peak",
    "mean",
    "fraction_050",
    "fraction_090",
    "spread",
    "hits",
    "exposures",
    "interframe",
    "x_offset",
    "y_offset",
    "unobserved",
    "forward",
    "lateral",
)
SHAPE = (len(CHANNELS), *PLAN)


@dataclass(frozen=True)
class Patch:
    channels: np.ndarray
    preview: grid.Preview


def reduction(stack):
    """Median of positive disparities, rounded to the sensor unit.

    Two observations per pixel are required even if there is only one
    nonzero candidate. A completely missing exposure is handled separately
    at acquisition. The spread is in source pixels.
    """
    if (
        not isinstance(stack, np.ndarray)
        or stack.dtype != np.uint16
        or stack.shape != (FRAMES, *sensor.SHAPE)
    ):
        raise ValueError("stationary stereo burst")
    ordered = np.sort(stack, axis=0)
    n = (ordered > 0).sum(axis=0)

    def select(k):
        return np.take_along_axis(ordered, np.clip(k, 0, FRAMES - 1)[None], 0)[
            0
        ].astype(float)

    mid = (select(FRAMES - 1 - n // 2) + select(FRAMES - (n + 1) // 2)) * 0.5
    span = (ordered[-1] - select(FRAMES - n)) / sensor.MULTIPLIER
    fused = np.where(n >= 2, np.rint(mid), 0).astype(np.uint16)
    return fused, n, span


def evidence(disparity, n, span, plane):
    z = sensor.depth_m(disparity)
    p = sensor.OFFSET + grid.directions() * z[..., None]
    valid = (
        (p[..., 0] > 0.61)
        & (p[..., 0] < 3.25)
        & (np.abs(p[..., 1]) < 1.48)
        & (p[..., 2] > -0.74)
        & (p[..., 2] < -0.08)
    )
    a, b, c = plane
    norm = np.sqrt(1 + a * a + b * b)
    vertical = np.array([-a, -b, 1.0]) / norm
    ahead = np.array([1.0, 0.0, 0.0]) - vertical[0] * vertical
    ahead /= np.linalg.norm(ahead)
    side = np.cross(vertical, ahead)
    x, y, h = np.einsum("ij,nj->in", np.stack([ahead, side, vertical]), p[valid])
    h -= c / norm
    u, v = grid.index(x, y)
    j, i = np.floor(u + 0.5).astype(int), np.floor(v + 0.5).astype(int)
    keep = (j >= 0) & (i >= 0) & (j < grid.COLS) & (i < grid.ROWS) & (abs(h) < 0.24)
    addr = (i * grid.COLS + j)[keep]
    heights = h[keep]
    count = np.bincount(addr, minlength=CELLS)
    end = np.cumsum(count)
    ordered = heights[np.lexsort((heights, addr))]
    seen = count > 0

    def q(rank):
        values = np.zeros(CELLS)
        values[seen] = ordered[(end - 1 - rank)[seen]]
        return values

    def mean(vals):
        return np.bincount(addr, weights=vals, minlength=CELLS) / np.maximum(1, count)

    med = 0.5 * (q(count // 2) + q((count - 1) // 2))
    lower = q((3 * count) // 4)
    upper = q((count - 1) // 4)
    rows, cols = np.indices(PLAN)
    # No invented support for an occluded cell. The context can change a
    # prediction there but never the measured coverage used for departure.
    return (
        np.stack(
            [
                med / HEIGHT_SCALE,
                lower / HEIGHT_SCALE,
                upper / HEIGHT_SCALE,
                q(0) / HEIGHT_SCALE,
                mean(heights) / HEIGHT_SCALE,
                mean(heights >= 0.05),
                mean(heights >= 0.09),
                (upper - lower) / HEIGHT_SCALE,
                np.minimum(1.0, np.sqrt(count) / 4),
                mean(n[valid][keep]) / FRAMES,
                mean(np.minimum(1.0, span[valid][keep] / 2.5)),
                mean((u - j)[keep]) * 2,
                mean((v - i)[keep]) * 2,
                ~seen,
                (cols.ravel() + 0.5) / grid.COLS,
                (rows.ravel() + 0.5) / grid.ROWS * 2 - 1,
            ]
        )
        .reshape(SHAPE)
        .astype("f4")
    )


def project(stack):
    fused, n, span = reduction(stack)
    preview = grid.preview(fused)
    if preview.plane is None:
        return Patch(np.zeros(SHAPE, "f4"), preview)
    return Patch(evidence(fused, n, span, preview.plane), preview)


def measured(channels):
    """Cells with at least two distinct angular rays after temporal fusion."""
    return channels[..., CHANNELS.index("hits"), :, :] >= 0.30
