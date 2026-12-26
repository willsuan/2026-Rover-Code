"""Build display surfels from completed, measured stereo frames.

The retrospective, voxel-merged cloud is never input to the camera benchmark.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np


COLUMNS = (
    "x",
    "y",
    "z",
    "gray",
    "confidence",
    "radius_m",
    "first",
    "last",
    "nx",
    "ny",
    "nz",
)


def samples(camera, left, measured, posterior, world_from_left, index, rgb=None):
    """Backproject observed sites. A local inverse-depth plane supplies the normal."""
    d = posterior.d
    w = posterior.weight
    norm = cv.GaussianBlur(w, (9, 9), 2.0)
    mu = cv.GaussianBlur(w * d, (9, 9), 2.0) / np.maximum(norm, 1e-6)
    # An inverse-depth plane d = a*x + b*y + c has camera normal (fa, fb, c).
    dx = cv.Sobel(mu, cv.CV_32F, 1, 0, scale=1 / 8)
    dy = cv.Sobel(mu, cv.CV_32F, 0, 1, scale=1 / 8)
    good = (
        (measured.weight >= 0.35)
        & (norm > 0.45)
        & (d >= 4.0)
        & (np.abs(d - mu) < 1.0)
        & (np.abs(dx) + np.abs(dy) < 1.5)
    )
    # Stagger the sampling grid to improve surface density with camera motion.
    j, i = np.nonzero(good[(index // 2) % 2 :: 2, index % 2 :: 2])
    j = j * 2 + (index // 2) % 2
    i = i * 2 + index % 2
    x = i.astype(np.float32) - camera.cx_px
    y = j.astype(np.float32) - camera.cy_px
    f = camera.f_px
    a, b, z = dx[j, i], dy[j, i], mu[j, i]
    n = -np.column_stack((f * a, f * b, z - x * a - y * b))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    v = np.column_stack((x, y, np.full_like(x, f)))
    xyz = v * (camera.baseline_m / z[:, None])
    r = world_from_left[:3, :3].astype(np.float32)
    t = world_from_left[:3, 3].astype(np.float32)
    quality = np.minimum(1, w[j, i] / 1.6) * np.minimum(1, z / 20)
    values = np.column_stack(
        (
            xyz @ r.T + t,
            left[j, i],
            quality,
            xyz[:, 2] / f,
            np.full_like(x, index),
            np.full_like(x, index),
            n @ r.T,
        )
    )
    return values if rgb is None else np.column_stack((values, rgb[j, i]))


def merge(observations, voxel_m=0.04):
    """Weight by stereo support and resolution, then coalesce in world voxels."""
    if not observations or not any(len(x) for x in observations):
        raise ValueError("no stereo observations")
    obs = np.concatenate(observations)
    cells = np.floor(obs[:, :3] / voxel_m).astype(np.int64)
    if np.max(np.abs(cells)) >= 1 << 20:
        raise ValueError("cloud extent")
    codes = (cells[:, 0] << 42) + (cells[:, 1] << 21) + cells[:, 2]
    _, idx = np.unique(codes, return_inverse=True)
    idx = idx.ravel()
    quality = obs[:, 4]
    weight = quality**2

    def add(values):
        return np.bincount(idx, weights=values)

    den = add(weight)
    out = np.column_stack([add(weight * col) / den for col in obs.T])
    # A saturated 255 times a float32 weight can round up before accumulation.
    out[:, 3] = np.clip(out[:, 3], 0, 255)
    out[:, 4] = 1 - np.exp(-add(quality))
    out[:, 5] = np.maximum(0.8 * voxel_m, out[:, 5] * 1.8)
    out[:, 6] = np.inf
    out[:, 7] = -np.inf
    np.minimum.at(out[:, 6], idx, obs[:, 6])
    np.maximum.at(out[:, 7], idx, obs[:, 7])
    length = np.linalg.norm(out[:, 8:11], axis=1)
    out[:, 8:11] /= np.maximum(length[:, None], 1e-6)
    keep = (length >= 0.45) & (out[:, 4] >= 0.07)
    return np.ascontiguousarray(out[keep], dtype="<f4")
