"""A small image-only grid search plus a separate rate integration.

The grid is an explicit approximation to the nominal simulated camera. A
different mount or timestamp spacing requires a different calibration.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import cv2 as cv
import numpy as np

from terrain_forecast.sensor import RIG
from rover_dynamics.observations import RADIUS, DT
from ..render import directions


def increments(gyro, encoder=None):
    """Three 0.5 s intervals between historical images, with no initial rate guess."""
    if (
        not isinstance(gyro, np.ndarray)
        or gyro.shape != (20,)
        or gyro.dtype.kind != "f"
        or not np.isfinite(gyro).all()
        or abs(gyro).max() > 8
    ):
        raise ValueError("measured yaw-rate history")
    if encoder is None:
        speed = np.zeros(20)
    elif (
        not isinstance(encoder, np.ndarray)
        or encoder.dtype.kind != "f"
        or encoder.shape != (20, 6)
        or not np.isfinite(encoder).all()
        or abs(encoder).max() > 20
    ):
        raise ValueError("measured wheel-rate history")
    else:
        speed = encoder.astype(float).mean(axis=-1) * RADIUS
    rates = np.column_stack((speed, gyro))
    # Each observed rate is at the end of a 100 ms block. The five
    # simulator ticks in a block motivate a 40/60 interpolation.
    average = 0.4 * rates[4:-1] + 0.6 * rates[5:]
    return (DT * average.reshape(3, 5, 2).sum(1)).astype("<f4")


def informative(steps, wheels):
    if (
        not isinstance(steps, np.ndarray)
        or steps.shape[-2:] != (3, 2)
        or not np.isfinite(steps).all()
        or type(wheels) is not bool
    ):
        raise ValueError("motion increments")
    return (abs(steps[..., 1]).max(-1) > 0.010) | (
        wheels & (abs(steps[..., 0]).max(-1) > 0.010)
    )


@dataclass(frozen=True)
class Projection:
    motions: np.ndarray
    row: np.ndarray
    column: np.ndarray
    warp: np.ndarray


@lru_cache(maxsize=1)
def projection():
    """Earlier pixel corresponding to a candidate current ground point."""
    row, col = np.mgrid[15:42:2, 16:80:2]
    rays = directions(4)[row, col].reshape(-1, 3) @ RIG.rotation().T
    if (rays[:, 2] > -0.1).any():
        raise ValueError("sampled a non-ground ray")
    xyz = rays * (-RIG.height_m / rays[:, 2:])
    ds, yaw = np.meshgrid(
        np.linspace(-0.08, 0.08, 9), np.linspace(-0.17, 0.17, 35), indexing="ij"
    )
    grid = np.column_stack((ds.ravel(), yaw.ravel()))
    angle = grid[:, 1, None]
    c, s = np.cos(angle), np.sin(angle)
    x, y = xyz[:, 0] + RIG.pose.x, xyz[:, 1] + RIG.pose.y
    # A constant-turn body travels on a circular arc between exposures.
    length = grid[:, 0, None] * np.sinc(angle / (2 * np.pi))
    dx = x * c - y * s - RIG.pose.x + length * np.cos(angle / 2)
    dy = x * s + y * c - RIG.pose.y + length * np.sin(angle / 2)
    q = np.stack((dx, dy, np.full_like(dx, -RIG.height_m)), -1) @ RIG.rotation()
    if (q[..., 2] <= 0).any():
        raise ValueError("behind camera")
    k = RIG.camera
    xy = (q[..., :2] / q[..., 2:] * [k.fx, k.fy] + [k.cx - 1.5, k.cy - 1.5]) / 4
    if (xy < 0).any() or (xy >= [95, 59]).any():
        raise ValueError("projection leaves image")
    p = Projection(grid.astype("<f4"), row.ravel(), col.ravel(), xy.astype("<f4"))
    for a in vars(p).values():
        a.flags.writeable = False
    return p


def normalize(rgb):
    """High-pass local normalization reduces dependence on common exposure."""
    frame = rgb.mean(-1, dtype=np.float32)
    detail = frame - cv.GaussianBlur(frame, (0, 0), 1.25)
    energy = cv.GaussianBlur(detail**2, (0, 0), 2.5)
    return detail / np.sqrt(4.0 + energy)


def surface(video):
    if (
        not isinstance(video, np.ndarray)
        or video.dtype != np.uint8
        or video.shape != (4, 60, 96, 3)
    ):
        raise ValueError("four 96 by 60 RGB frames required")
    p = projection()
    values = np.zeros((3, len(p.motions)), dtype="<f4")
    # Missing regions cannot be used as stationary scene structure.
    if (video[:, 15:42, 14:82].max(-1) == 0).mean((1, 2)).max() > 0.08:
        return values, False
    frames = [normalize(image) for image in video]
    if any(np.mean(f[p.row, p.column] ** 2) < 0.06 for f in frames):
        return values, False
    for i, (a, b) in enumerate(zip(frames[:-1], frames[1:])):
        warped = cv.remap(a, p.warp, None, cv.INTER_LINEAR)
        observed = b[p.row, p.column]
        norm = np.sqrt((warped * warped).sum(1) * np.sum(observed * observed) + 0.01)
        values[i] = np.einsum("ij,j->i", warped, observed) / norm
    return values, True
