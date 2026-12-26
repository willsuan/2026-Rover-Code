"""Camera-only response evidence. No measured rate can enter this module."""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import cv2 as cv
import numpy as np
from terrain_forecast.sensor import RIG
from ..association.motion import normalize
from ..render import directions

# Translation and yaw relative to the prior, evaluated at metric candidate poses.
STEP = np.array([0.006, 0.003])
GRID = np.stack(np.mgrid[-6:7, -13:14], -1)
SIZE = GRID.shape[:2]
WIDTH = int(np.prod(SIZE)) + 2
SCALE = np.array([0.024, 0.032], dtype="<f4")
for _a in (STEP, GRID, SCALE):
    _a.flags.writeable = False


@dataclass(frozen=True)
class Planes:
    row: np.ndarray
    column: np.ndarray
    warp: np.ndarray
    half: np.ndarray


@lru_cache(maxsize=1)
def planes():
    """A 3D rigid rotation and translation followed by pinhole projection.

    Use an interior ground patch away from the rover body. Some light may
    come from obstacles above that plane. It remains matching noise here.
    """
    row, col = np.mgrid[22:42:2, 14:82:2]
    rays = directions(4)[row, col].reshape(-1, 3) @ RIG.rotation().T
    if np.max(rays[:, 2]) >= -0.15:
        raise ValueError("not ground facing")
    xyz = rays * (-RIG.height_m / rays[:, 2:])
    X, Y, Z = xyz.T
    X = X + RIG.pose.x
    half = np.array([20, 62], dtype=np.int32)
    ds, yaw = np.mgrid[-20:21, -62:63].reshape(2, -1, 1) * STEP[:, None, None]
    c, s = np.cos(yaw), np.sin(yaw)
    length = ds * np.sinc(yaw / (2 * np.pi))
    dx = X * c - Y * s - RIG.pose.x + length * np.cos(0.5 * yaw)
    dy = X * s + Y * c + length * np.sin(0.5 * yaw)
    q = np.stack([dx, dy, np.broadcast_to(Z, dx.shape)], -1) @ RIG.rotation()
    k = RIG.camera
    xy = (q[..., :2] / q[..., 2:] * [k.fx, k.fy] + [k.cx - 1.5, k.cy - 1.5]) / 4
    if np.min(q[..., 2]) <= 0 or not np.isfinite(xy).all():
        raise ValueError("projection domain")
    # Large shifted rotations may leave the image. Mask those pixels when scoring.
    grid = Planes(
        row.ravel(), col.ravel(), xy.reshape(41, 125, -1, 2).astype("<f4"), half
    )
    for a in vars(grid).values():
        a.flags.writeable = False
    return grid


def projected(a, b, mean, p):
    shift = mean / STEP
    center = np.rint(shift).astype(np.int32)
    index = p.half + center
    i, j = index
    if (abs(center) > p.half - np.array([6, 13])).any():
        return None
    xy = p.warp[i - 6 : i + 7, j - 13 : j + 14].reshape(-1, len(p.row), 2)
    w = cv.remap(a, xy, None, cv.INTER_LINEAR)
    y = b[p.row, p.column]
    # Reject an angle prior whose full comparison region is poorly supported.
    inside = (
        (xy[:, :, 0] >= 0)
        & (xy[:, :, 0] < 95)
        & (xy[:, :, 1] >= 0)
        & (xy[:, :, 1] < 59)
    )
    if inside.sum(1).min() < 0.93 * len(y):
        return None
    w *= inside
    aa = np.einsum("ij,ij->i", w, w)
    bb = np.einsum("ij,j->i", inside, y * y)
    corr = np.einsum("ij,j->i", w, y) / np.sqrt(aa * bb + 0.01)
    return np.concatenate([corr, center - shift]).astype("<f4")


def evidence(video, arc):
    if (
        not isinstance(video, np.ndarray)
        or video.dtype != np.uint8
        or video.shape != (4, 60, 96, 3)
        or not isinstance(arc, np.ndarray)
        or arc.dtype.kind != "f"
        or arc.shape != (3, 2)
        or not np.isfinite(arc).all()
        or np.max(abs(arc)) > 2
    ):
        raise ValueError("four historical camera exposures and a motion prior required")
    if np.max((video[:, 15:42, 14:82].max(-1) == 0).mean((1, 2))) > 0.08:
        return None
    p = planes()
    frames = [normalize(f) for f in video]
    if any(np.mean(f[p.row, p.column] ** 2) < 0.06 for f in frames):
        return None
    rows = [
        projected(a, b, m, p)
        for a, b, m in zip(frames[:-1], frames[1:], arc, strict=True)
    ]
    if any(r is None for r in rows):
        return None
    return np.stack(rows)


def fixed(features):
    """Sub-pixel angular correction. Marginalize over possible translations."""
    scores = features[:, :-2].reshape(3, *SIZE)
    delta = (GRID + features[:, None, None, -2:]) * STEP
    norm = (delta / np.array([0.009, 0.014])) ** 2
    likelihood = (scores - 0.01 * norm.sum(-1)) * 24.0
    weights = np.exp(likelihood - likelihood.max((1, 2), keepdims=True))
    proposal = (weights * delta[..., 1]).sum((1, 2)) / weights.sum((1, 2))
    return proposal[:, None]


def views(features):
    """Direct and reflected cost maps with the fractional center in bin units."""
    if (
        features.shape[-2:] != (3, WIDTH)
        or features.dtype != np.float32
        or not np.isfinite(features).all()
        or np.max(abs(features)) > 1.001
    ):
        raise ValueError("camera score volume")
    x = features.copy()
    x[..., :-2] *= 3.0
    y = x.copy()
    y[..., :-2] = (
        x[..., :-2].reshape(*x.shape[:-1], *SIZE)[..., ::-1].reshape(*x.shape[:-1], -1)
    )
    y[..., -1] *= -1
    return np.stack([x, y], axis=-2)


def predict(x, members):
    """Read out motion corrections without loading a training framework."""
    if len(members) != 3:
        raise ValueError("three readers required")
    tensor = views(x)
    innovations = []
    for weights in members:
        y = tensor
        for i in (0, 2, 4):
            y = y @ weights[f"{i}.weight"].T + weights[f"{i}.bias"]
            if i < 4:
                y = y * (0.5 + 0.5 * np.tanh(0.5 * y))
        output = 0.5 * (y[..., 0, :] + np.array([1, -1], "f") * y[..., 1, :])
        innovations.append(np.tanh(output) * SCALE)
    return np.mean(innovations, axis=0)
