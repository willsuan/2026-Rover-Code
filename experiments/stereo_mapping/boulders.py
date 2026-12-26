"""Convex rock primitives for close views in the procedural camera fixture."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Rock:
    centre: np.ndarray  # right, up, forward, in metres
    planes: np.ndarray  # outward unit normals and offsets relative to the centre
    radius: float
    color: np.ndarray


def rock(rng, x, y, z, rx, rz, peak, dark, yaw):
    """Clip a tilted anisotropic boulder by irregularly spaced fracture planes."""
    n = 30
    i = np.arange(n)
    v = 1 - (2 * i + 1) / n
    a = i * 2.399963 + rng.uniform(0, 6.28)
    r = np.sqrt(1 - v**2)
    normals = np.column_stack((r * np.cos(a), v, r * np.sin(a)))
    normals /= [rx, 0.63 * peak, rz]
    c, s = math.cos(yaw), math.sin(yaw)
    normals = normals @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    tilt = rng.uniform(-0.29, 0.29)
    c, s = math.cos(tilt), math.sin(tilt)
    normals = normals @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    offsets = rng.uniform(0.74, 1.0, size=n)
    planes = (
        np.column_stack((normals, offsets)) / np.linalg.norm(normals, axis=1)[:, None]
    )
    color = np.array([95, 84, 80] if dark else [187, 112, 70], np.float32)
    return Rock(
        np.array([x, y + 0.3 * peak, z], np.float32),
        planes.astype(np.float32),
        1.7 * max(rx, rz, 0.63 * peak),
        color * rng.uniform(0.82, 1.12),
    )


def occluder(item, x, z, out):
    """Upper envelope of each block for casting its shadow onto the terrain."""
    cx, cy, cz = item.centre
    ii = np.flatnonzero(np.abs(x - cx) <= item.radius)
    jj = np.flatnonzero(np.abs(z[:, 0] - cz) <= item.radius)
    if not len(ii) or not len(jj):
        return
    u, v = x[ii] - cx, z[jj] - cz
    high = np.full((len(jj), len(ii)), np.inf, np.float32)
    low = -high
    for a, b, c, w in item.planes:
        if b == 0:
            high[a * u + c * v > w] = -np.inf
            continue
        y = (w - a * u - c * v) / b
        if b > 0:
            np.minimum(high, y, out=high)
        else:
            np.maximum(low, y, out=low)
    area = out[jj[0] : jj[-1] + 1, ii[0] : ii[-1] + 1]
    np.maximum(area, np.where(high >= low, high + cy, -np.inf), out=area)


def bounds(camera, pose, item):
    delta = item.centre * [1, -1, 1] - pose[:3, 3]
    x, y, z = delta @ pose[:3, :3]
    r = item.radius
    if (
        z + r <= 0
        or (abs(x) - r) * camera.f_px
        > (z + r) * max(camera.cx_px, camera.width - camera.cx_px)
        or (abs(y) - r) * camera.f_px
        > (z + r) * max(camera.cy_px, camera.height - camera.cy_px)
    ):
        return None

    def extent(p, c, n):
        if z <= r:
            return slice(0, n)
        u = [c + camera.f_px * (p + a) / (z + b) for a in (-r, r) for b in (-r, r)]
        return slice(max(0, math.floor(min(u))), max(0, min(n, math.ceil(max(u)) + 1)))

    return extent(y, camera.cy_px, camera.height), extent(x, camera.cx_px, camera.width)


def overlay(camera, pose, rocks, d, x, z, color):
    """Clip optical rays to convex half spaces. Preserve the nearest surface."""
    origin = pose[:3, 3].astype(np.float32) * np.array([1, -1, 1], np.float32)
    u = (np.arange(camera.width, dtype=np.float32) - camera.cx_px) / camera.f_px
    v = (camera.cy_px - np.arange(camera.height, dtype=np.float32)) / camera.f_px
    rx = pose[0, 0] * u + pose[0, 2]
    rz = pose[2, 0] * u + pose[2, 2]
    foreground = np.zeros_like(d, dtype=bool)
    for item in rocks:
        area = bounds(camera, pose, item)
        if area is None or d[area].size == 0:
            continue
        row, col = area
        near = np.zeros_like(d[area])
        far = np.full_like(near, np.inf)
        face = np.zeros_like(near, dtype=np.uint8)
        normal = item.planes[:, :3]
        offset = item.planes[:, 3] + normal @ (item.centre - origin)
        for k, (a, b, c) in enumerate(normal):
            slope = (a * rx[col] + c * rz[col]) + b * v[row, None]
            parallel = np.abs(slope) < 1e-8
            t = offset[k] / np.where(parallel, 1, slope)
            entering = (slope < -1e-8) & (t > near)
            near[entering] = t[entering]
            face[entering] = k
            np.minimum(far, t, where=slope > 1e-8, out=far)
            if offset[k] < 0:
                far[parallel] = -np.inf
        depth = camera.f_px * camera.baseline_m / np.maximum(near, 1e-6)
        visible = (near > 0) & (near < far) & (depth > d[area])
        if not visible.any():
            continue
        foreground[area][visible] = True
        d[area][visible] = depth[visible]
        x[area][visible] = (origin[0] + near * rx[col])[visible]
        z[area][visible] = (origin[2] + near * rz[col])[visible]
        n = normal[face[visible]]
        sun = np.maximum(0, (-n[:, 0] + 0.82 * n[:, 1] + -0.5 * n[:, 2]) / 1.3865)
        sky = np.array([0.43, 0.51, 0.66], np.float32) * (1 + 0.35 * n[:, 1:2])
        direct = np.array([1.0, 0.91, 0.79], np.float32) * sun[:, None]
        color[area][visible] = item.color * (sky + direct)
    return foreground
