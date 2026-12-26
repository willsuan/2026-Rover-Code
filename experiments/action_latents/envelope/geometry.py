"""Stereo proximity to a segment chain in a ground-aligned, body-centric frame.

All geometry comes from an exposure, a predicted planar path and nominal
suspension endpoints. The command path has no sensor or neural inputs.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from contact_study.evidence import front
from rover_dynamics.motion import integrate
from rover_dynamics.observations import TRACK
from terrain_forecast import preview

SIGMA = 0.10
FLOOR, TOP = 0.040, 0.090
DRIVE = (0.06, 0.24, 0.26, 0.18, 0.10, 0.06, 0.04, 0.02, 0.01, 0.0)
TURN = (0.038, 0.165, 0.15, 0.08, 0.04, 0.02, 0.01, 0.005, 0.003, 0.0)


def finite(x, shape, bound):
    return (
        isinstance(x, np.ndarray)
        and x.dtype.kind == "f"
        and x.shape == shape
        and np.isfinite(x).all()
        and np.max(abs(x)) <= bound
    )


def filtered(past, plans):
    if not finite(past, (20, 2), 1.200001) or not finite(plans, (7, 20, 2), 1.200001):
        raise ValueError("twenty commands per side required")
    a = np.concatenate((np.broadcast_to(past[-9:], (7, 9, 2)), plans), axis=1).astype(
        float
    )
    history = np.lib.stride_tricks.sliding_window_view(a, 10, axis=1)[..., ::-1]
    forward = history.mean(2) @ np.array(DRIVE)
    turn = ((history[:, :, 1] - history[:, :, 0]) / TRACK) @ np.array(TURN)
    return integrate(np.stack((forward, np.zeros_like(forward), turn), axis=-1)).astype(
        "<f4"
    )


def links(path):
    if not finite(path, (7, 20, 3), 20.0):
        raise ValueError("invalid planar paths")
    pose = np.zeros((7, 21, 3), dtype=float)
    pose[:, 1:] = path
    x, y, yaw = np.moveaxis(pose, -1, 0)
    c, s = np.cos(yaw)[..., None], np.sin(yaw)[..., None]
    u, v = front().astype(float).T
    return np.stack(
        (x[..., None] + u * c - v * s, y[..., None] + u * s + v * c), axis=-1
    )


def points(field):
    if not finite(field, preview.SHAPE, 1.0) or np.any(field[1] < 0):
        raise ValueError("invalid stereo field")
    if not field[1].any():
        raise ValueError("a missing exposure is not a clear path")
    row, col = np.where((field[1] > 0) & (field[0] > FLOOR))
    xy = np.column_stack(
        (
            preview.X_MIN + (col + 0.5) * preview.RES,
            preview.Y_MIN + (row + 0.5) * preview.RES,
        )
    )
    weight = np.clip((field[0, row, col].astype(float) - FLOOR) / (TOP - FLOOR), 0, 1)
    return xy, weight


def distance2(xy, lines):
    """Squared minimum distances per drive and point, segments and end poses."""
    # Use projection onto finite line segments. Degenerate edges still have
    # their point distance. Do not extrapolate at the two ends of the drive.
    origin = lines[:, None, :-1]
    vx, vy = np.moveaxis(lines[:, None, 1:] - origin, -1, 0)
    dx = xy[None, :, None, None, 0] - origin[..., 0]
    dy = xy[None, :, None, None, 1] - origin[..., 1]
    squared = vx * vx + vy * vy
    dot = dx * vx + dy * vy
    t = np.divide(dot, squared, out=np.zeros_like(dot), where=squared > 0)
    np.clip(t, 0, 1, out=t)
    return (
        (np.square(dx - t * vx) + np.square(dy - t * vy)).min((2, 3)),
        (np.square(dx - vx) + np.square(dy - vy)).min((2, 3)),
    )


@dataclass(frozen=True)
class Proximity:
    swept: np.ndarray
    poses: np.ndarray


def proximity(field, path):
    xy, weight = points(field)
    lines = links(path)
    peaks = np.zeros((2, len(path)))
    # Bound working memory even if every stereo cell has a high obstacle.
    for first in range(0, len(xy), 128):
        batch = slice(first, first + 128)
        for i, d2 in enumerate(distance2(xy[batch], lines)):
            value = weight[batch] * np.exp(-0.5 * d2 / SIGMA**2)
            peaks[i] = np.maximum(peaks[i], value.max(1))
    return Proximity(*peaks)
