"""Transport a short inverse-depth sweep into the previous stereo pair."""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from stereo_odometry.motion import invert
from . import geometry as g

LOCAL = (
    "intensity",
    "u",
    "v",
    "disparity",
    "support",
    "subpixel",
    "phase",
    "west",
    "east",
    "north",
    "south",
    "blur",
    "texture",
    "spread",
)
OFFSETS = (-1, 0, 1)
TEMPORAL = ("last_left", "last_right", "available_left", "available_right") + tuple(
    f"{side}_cost_{j}" for j in OFFSETS for side in ("left", "right")
)
INPUT = LOCAL + TEMPORAL


@dataclass(frozen=True)
class Rays:
    indices: np.ndarray
    data: np.ndarray


def sample(image, x, y):
    return cv.remap(image, x, y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def backward(camera, pose, x, y):
    """For each current-right pixel, return the two previous reprojection functions.

    Coordinates are integer-centred. Scale XYZ by d/B so that each transformed
    coordinate is affine in disparity before homogeneous division.
    """
    p = invert(g.right_from_left(camera) @ pose).astype(np.float32)
    t = p[:3, 3] / camera.baseline_m
    u, v = x - camera.cx_px, y - camera.cy_px
    q = [p[i, 0] * u + p[i, 1] * v + p[i, 2] * camera.f_px for i in range(3)]

    def at(d):
        z = q[2] + t[2] * d
        scale = camera.f_px / np.maximum(z, 0.15 * camera.f_px)
        a = (q[0] + t[0] * d) * scale + camera.cx_px
        b = (q[1] + t[1] * d) * scale + camera.cy_px
        return a, a - d * scale, b, (d > 0) & (z > 0.15 * camera.f_px)

    return at


def describe(previous, left, depth, pose, *, rng=None, limit=None):
    """The right exposure at the requested instant is intentionally unavailable."""
    camera = previous.camera
    x, y = g.grid(camera)
    d = depth.d
    u = x + d
    valid = depth.valid & (u < camera.width - 1)
    indices = np.flatnonzero(valid)
    if limit is not None and len(indices) > limit:
        indices = np.sort(rng.choice(indices, limit, replace=False))

    def take(a):
        return a.ravel()[indices]

    f = left.astype(np.float32)
    now = [sample(f, u + j, y) for j in OFFSETS]
    centre = now[1]
    blurred = cv.blur(f, (5, 5))
    texture = np.sqrt(np.maximum(0, cv.blur(f * f, (5, 5)) - blurred**2))
    mean_d = cv.blur(d, (3, 3)) / np.maximum(
        cv.blur(depth.valid.astype(np.float32), (3, 3)), 1e-5
    )
    phase = take(d) - np.floor(take(d))
    local = [
        take(centre),
        take(x),
        take(y),
        take(d),
        take(depth.weight),
        np.sin(2 * np.pi * phase),
        np.cos(2 * np.pi * phase),
        take(now[0] - centre),
        take(now[2] - centre),
        take(sample(f, u, y - 1) - centre),
        take(sample(f, u, y + 1) - centre),
        take(sample(blurred, u, y) - centre),
        take(sample(texture, u, y)),
        take(np.minimum(np.abs(d - mean_d), 3)),
    ]
    project = backward(camera, pose, x, y)
    past = (previous.left.astype(np.float32), previous.right.astype(np.float32))
    values, available, costs = [], [], []
    for shift, query in zip(OFFSETS, now, strict=True):
        a, b, v, front = project(d + shift)
        visible = valid & front & (v >= 0) & (v < camera.height - 1)
        visible &= (u + shift >= 0) & (u + shift < camera.width - 1)
        for prev, px in zip(past, (a, b), strict=True):
            ok = visible & (px >= 0) & (px < camera.width - 1)
            error = sample(prev, px, v) - query
            if shift == 0:
                values.append(take(np.where(ok, error, 0)))
                available.append(take(ok))
            # Aggregate per-ray correspondence costs across a sloped patch.
            # Masked rays do not become zero-cost correspondences.
            weight = cv.blur(ok.astype(np.float32), (5, 5))
            residual = cv.blur(np.minimum(np.abs(error), 40) * ok, (5, 5))
            costs.append(
                take(np.where(weight > 0.1, residual / np.maximum(weight, 0.1), 20))
            )
    data = np.column_stack(local + values + available + costs)
    if data.dtype != np.float32 or not np.isfinite(data).all():
        raise ValueError("invalid projected ray features")
    return Rays(indices, data)
