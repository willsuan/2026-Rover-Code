"""Project the observed left view onto a moving estimated ground plane.

Purely predictive. Invalid correspondences receive this observation's row
colour, with a separate validity bit. No actual motion or texture parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from terrain_forecast import sensor
from ..render import directions


@dataclass(frozen=True)
class Ground:
    rotation: np.ndarray  # Optical columns in the body frame.
    height: np.ndarray
    measured: np.ndarray


def plane(disparity):
    """Robustly fit inverse axial depth in the lower part of each view.

    The ideal inverse-depth plane has coefficients -R[2,:] / height.
    Infer camera pitch, roll and height. Preserve the nominal mounting yaw
    because the floor cannot constrain yaw. Fallback uses the known mount.
    """
    if (
        disparity.ndim != 3
        or disparity.shape[1:] != sensor.SHAPE
        or disparity.dtype != np.uint16
        or not len(disparity)
    ):
        raise ValueError("disparity batch")
    rig = sensor.RIG
    n = len(disparity)
    rows = np.s_[26::3, 9::4]
    rays = sensor.rays()[rows].reshape(-1, 3)
    z = disparity[(slice(None), *rows)].reshape(n, -1) / sensor.SCALE
    valid = (z >= 1 / 5.8) & (z <= 1 / 0.24)
    guess = np.tile(-rig.rotation()[2] / rig.height_m, (n, 1))
    for radius in (0.14, 0.07, 0.035, 0.02):
        err = (z - guess @ rays.T) / radius
        w = valid / (1 + err**2)
        reg = np.eye(3) * 0.05
        normal = rays.T @ (w[..., None] * rays) + reg
        rhs = (w * z) @ rays + guess @ reg
        guess = np.linalg.solve(normal, rhs[..., None])[..., 0]
    h = 1 / np.maximum(np.linalg.norm(guess, axis=-1), 1.0e-8)
    up = -guess * h[:, None]
    forward = np.array([0.0, 0.0, 1.0]) - up[:, 2:] * up
    forward /= np.maximum(np.linalg.norm(forward, axis=-1, keepdims=True), 1.0e-8)
    left = np.cross(up, forward)
    rotation = np.stack((forward, left, up), 1)
    good = (
        ((w > 0.5).sum(1) >= 180)
        & (h > 0.54)
        & (h < 1.0)
        & (up[:, 1] < -0.6)
        & (np.abs(up[:, 0]) < 0.3)
    )
    return Ground(
        np.where(good[:, None, None], rotation, rig.rotation()),
        np.where(good, h, rig.height_m),
        good,
    )


def observed_rows(video):
    """Mean over valid columns in each of 15 strips of the most recent image."""
    if video.dtype != np.uint8 or video.ndim != 4 or video.shape[1:] != (60, 96, 3):
        raise ValueError("left image batch")
    v = video.reshape(-1, 15, 384, 3)
    valid = np.any(v, axis=-1)
    return (v.sum(2, dtype=np.float32) / np.maximum(valid.sum(2)[..., None], 1)).astype(
        "f"
    )


def coordinates(ground, path):
    """Backward map from the proposed view to the observed 96 by 60 image."""
    if (
        path.ndim != 4
        or path.shape[1:] != (7, 4, 3)
        or path.shape[0] != len(ground.height)
        or path.dtype.kind != "f"
        or not np.isfinite(path).all()
        or np.max(abs(path)) > 20
    ):
        raise ValueError("forecast camera motion")
    rig = sensor.RIG
    k = rig.camera
    r = ground.rotation
    # A pitch or roll change during the proposed drive is unknown here.
    rays = directions(16).reshape(-1, 3) @ r.transpose(0, 2, 1)
    depth = ground.height[:, None] / np.maximum(-rays[..., 2], 0.01)
    see = (rays[..., 2] < -0.01) & (depth * np.linalg.norm(rays, axis=-1) < 10)
    xy = rays[..., :2] * depth[..., None]
    px, py, theta = path.astype(float).transpose(3, 0, 1, 2)
    c = np.cos(theta)[..., None]
    s = np.sin(theta)[..., None]
    x = xy[:, None, None, :, 0] + rig.pose.x
    y = xy[:, None, None, :, 1] + rig.pose.y
    dx = px[..., None] + c * x - s * y - rig.pose.x
    dy = py[..., None] + s * x + c * y - rig.pose.y
    dz = -np.broadcast_to(ground.height[:, None, None, None], dx.shape)
    optical = np.stack((dx, dy, dz), -1) @ r[:, None, None]
    z = optical[..., 2]
    u = (k.fx * optical[..., 0] / np.maximum(z, 0.1) + k.cx - 1.5) / 4.0
    v = (k.fy * optical[..., 1] / np.maximum(z, 0.1) + k.cy - 1.5) / 4.0
    mask = see[:, None, None, :] & (z > 0.1) & (u >= 0) & (u < 95) & (v >= 0) & (v < 59)
    return np.clip(u, 0, 94.99999), np.clip(v, 0, 58.99999), mask


def forecast(image, ground, path):
    base = observed_rows(image)
    u, v, mask = coordinates(ground, path)
    x, y = u.astype(np.int32), v.astype(np.int32)
    f = (u - x)[..., None]
    g = (v - y)[..., None]
    b = np.arange(len(base))[:, None, None, None]
    top = (1 - f) * image[b, y, x] + f * image[b, y, x + 1]
    bot = (1 - f) * image[b, y + 1, x] + f * image[b, y + 1, x + 1]
    out = (1 - g) * top + g * bot
    # Preserve the fact that the optical ray landed on a missing column.
    ok = image.max(-1) > 0
    valid = mask & ok[b, y, x] & ok[b, y + 1, x] & ok[b, y, x + 1] & ok[b, y + 1, x + 1]
    rows = np.repeat(base, 24, axis=1)
    out = np.where(valid[..., None], out, rows[:, None, None])
    shape = (len(base), 7, 4, 15, 24)
    return out.reshape(*shape, 3).astype("f"), valid.reshape(shape)
