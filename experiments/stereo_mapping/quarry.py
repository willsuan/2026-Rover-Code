"""Original procedural stereo fixture on a sunlit, eroded height field.

The renderer uses the first terrain intersection along each ray. There is no
image warping from one side of the pair to the other. No external assets.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np

from stereo_quality.data import Images, Stereo
from stereo_odometry.motion import transform
from . import boulders


DEMO = 2027
CAMERA = Stereo(512, 384, 388.0, 255.5, 191.5, 0.0, 0.24, 96)
CELL = 0.022
SIZE = 2048
X0 = -0.5 * CELL * SIZE
Z0 = -1.0


@dataclass(frozen=True)
class Terrain:
    height: np.ndarray
    albedo: np.ndarray
    dust: np.ndarray
    rocks: tuple[boulders.Rock, ...] = ()

    def elevation(self, x, z):
        return cv.remap(
            self.height,
            (x - X0) / CELL,
            (z - Z0) / CELL,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_CONSTANT,
            borderValue=-100.0,
        )


def noise(rng, spacing, size=SIZE):
    n = max(2, round(size * CELL / spacing))
    base = rng.standard_normal((n, n), dtype=np.float32)
    return cv.resize(base, (size, size), interpolation=cv.INTER_CUBIC)


def shadow(height, blockers):
    """Scan the upper horizon along a slanted sun direction. Heights are positive up."""
    top = np.empty_like(height)
    top[:, 0] = blockers[:, 0]
    for k in range(1, height.shape[1]):
        prior = top[:, k - 1]
        if k % 2:
            prior = np.concatenate((prior[:1], prior[:-1]))
        top[:, k] = np.maximum(blockers[:, k], prior - 0.82 * CELL)
    lit = np.clip(1 - (top - height) / 0.035, 0, 1)
    return cv.GaussianBlur(lit, (5, 5), 0.8)


def light(height, kind, broad, grit, blockers):
    """Sun, sky fill, concavity shade, horizontal strata and mineral variation."""
    dx = cv.Sobel(height, cv.CV_32F, 1, 0, scale=1 / (8 * CELL))
    dz = cv.Sobel(height, cv.CV_32F, 0, 1, scale=1 / (8 * CELL))
    diffuse = (dx + 0.82 + 0.5 * dz) / np.sqrt((1 + dx**2 + dz**2) * 1.9224)
    sunlight = shadow(height, blockers) * np.clip(diffuse, 0, 1)
    smooth = cv.blur(height, (27, 27))
    slope = np.clip((height - smooth) * 2, -0.34, 0.12)
    band = 0.5 + 0.5 * np.cos(11 * height + 1.1 * broad)
    vein = np.clip(8 * band - 7, 0, 1)
    # Sand, oxidized sandstone and dark angular inclusions.
    materials = np.array([[182, 134, 91], [174, 92, 54], [91, 75, 69]], np.float32)
    stone = kind > 0
    surface = 1 + 0.075 * broad + 0.09 * grit
    surface += stone * (0.18 * band + 0.12 * vein - 0.1)
    colors = np.empty(height.shape + (3,), np.uint8)
    for j, (fill, sun) in enumerate(((0.43, 1.02), (0.49, 0.94), (0.62, 0.84))):
        shade = (fill + sun * sunlight) * (1 + slope)
        value = materials[kind, j] * surface * shade
        colors[:, :, j] = np.clip(value, 6, 255)
    return colors


def terrain(seed):
    """Place ridges away from the camera track and cut irregular facets into them."""
    rng = np.random.default_rng(seed)
    x = X0 + np.arange(SIZE, dtype=np.float32) * CELL
    z = Z0 + np.arange(SIZE, dtype=np.float32)[:, None] * CELL
    broad, crags, grit = (noise(rng, s) for s in (3.1, 0.42, 0.075))
    softness = np.clip(0.12 + np.abs(x) * 0.17, 0.12, 1)
    floor = 0.10 * np.sin(z * 0.67) + softness * (0.29 * broad + 0.05 * crags)
    floor += 0.005 * grit
    height = floor.copy()
    kind = np.zeros_like(height, np.uint8)
    rocks = []
    fragments = np.random.default_rng(seed + 1753)

    def rock(cx, cz, rx, rz, peak, dark=False, angle=0.0, mesa=False):
        if not mesa and rx > 0.285:
            ground = floor[round((cz - Z0) / CELL), round((cx - X0) / CELL)]
            rocks.append(
                boulders.rock(fragments, cx, ground, cz, rx, rz, peak, dark, angle)
            )
            return
        size = math.hypot(rx, rz) * 1.25
        i = np.flatnonzero(np.abs(x - cx) < size)
        j = np.flatnonzero(np.abs(z[:, 0] - cz) < size)
        if not len(i) or not len(j):
            return
        area = np.s_[j[0] : j[-1] + 1, i[0] : i[-1] + 1]
        a = x[i] - cx
        b = z[j] - cz
        c, s = math.cos(angle), math.sin(angle)
        u, v = (c * a + s * b) / rx, (-s * a + c * b) / rz
        border = np.maximum(np.abs(u), np.abs(v))
        border = np.maximum(border, 0.68 * np.abs(u - 0.12 + v))
        border = np.maximum(border, 0.61 * np.abs(u + 0.18 - v))
        border += 0.033 * crags[area] + 0.004 * grit[area]
        # A slanted cap, chipped flanks and an intermittent sediment step.
        cap = 1 - 0.22 * u + 0.12 * v - 0.22 * np.maximum(0, -u - v)
        cap = np.minimum(cap, 1.05 + 0.52 * u - 0.45 * v)
        cap = np.minimum(cap, 1.15 - 0.13 * u + 0.65 * v)
        cap += 0.023 * crags[area]
        ramp = (1 - border) * (3.15 if mesa else 1.75)
        h = np.maximum(0, np.minimum(cap, ramp)) * peak
        if mesa:
            h = 0.74 * h + 0.26 * np.floor(3 * h) / 3
            h += 0.09 * np.maximum(0, 1 - border * 0.72) * peak
        surface = floor[area] + h
        visible = surface > height[area]
        height[area][visible] = surface[visible]
        kind[area][visible] = 2 if dark else 1

    # A different skyline, valley walls and rubble on every seeded site.
    for cx in np.arange(-21, 22, 3.7):
        rock(
            cx + rng.uniform(-1, 1),
            rng.uniform(29, 38),
            rng.uniform(2.3, 5.6),
            rng.uniform(3.5, 6.5),
            rng.uniform(4.2, 10.0),
            angle=rng.uniform(0, 1),
            mesa=True,
        )
    for side in (-1, 1):
        for zc in (11, 18, 25, 30):
            rock(
                side * rng.uniform(8.5, 13),
                zc + rng.uniform(-2, 2),
                rng.uniform(3.8, 5.5),
                rng.uniform(3.5, 6),
                rng.uniform(2.0, 6.6),
                angle=rng.uniform(-0.35, 0.35),
                mesa=True,
            )
    if seed == DEMO:
        rock(4.8, 23.0, 2.3, 2.1, 5.6, angle=0.23, mesa=True)
        rock(2.8, 23.4, 0.83, 1.26, 4.0, angle=0.45, mesa=True)
        rock(-3.6, 17.2, 1.7, 2.6, 2.75, angle=-0.28, mesa=True)
        rock(-2.55, 6.85, 1.34, 1.03, 1.94, dark=True, angle=0.22)
        rock(-1.57, 6.21, 0.71, 0.68, 0.86, angle=-0.85)
        rock(-1.35, 5.79, 0.44, 0.35, 0.36, angle=-0.42)
        rock(-2.02, 5.79, 0.47, 0.62, 0.59, dark=True, angle=0.25)
        rock(-3.43, 6.02, 1.41, 0.74, 1.15, dark=True, angle=-0.71)
        rock(-2.83, 5.73, 0.94, 0.5, 0.58, dark=True, angle=0.5)
        rock(2.22, 11.8, 1.08, 1.22, 1.11, angle=-0.14)
    else:
        for k in range(9):
            side = rng.choice((-1, 1))
            large = k >= 6
            extent = rng.uniform(0.7, 1.7) * (1.5 if large else 1)
            rock(
                side * (extent + rng.uniform(1.6, 3.4)),
                rng.uniform(20, 29) if large else rng.uniform(5, 18),
                extent,
                extent * rng.uniform(0.7, 1.1),
                extent * rng.uniform(0.6, 2.1),
                dark=rng.random() < 0.34,
                angle=rng.uniform(-1.1, 1.1),
                mesa=large,
            )
    for _ in range(1800):
        cx = rng.uniform(-8, 8)
        size = 0.033 + 0.32 * rng.random() ** 5
        if abs(cx) < 1.4 and size > 0.11:
            continue
        rock(
            cx,
            rng.uniform(0, 29),
            size,
            size * rng.uniform(0.4, 1.2),
            size * rng.uniform(0.25, 1.0),
            dark=rng.random() < 0.53,
            angle=rng.uniform(-1.5, 1.5),
        )
    blockers = height.copy()
    for item in rocks:
        boulders.occluder(item, x, z, blockers)
    color = light(height, kind, broad, grit, blockers)
    dust = rng.standard_normal((768, 768), dtype=np.float32)
    return Terrain(height, color, dust, tuple(rocks))


def track(seed, fraction):
    """A smooth 14.4 m camera dolly. No claim of vehicle dynamics."""
    phase = 0.0 if seed == DEMO else float(np.random.default_rng(seed).uniform(-3, 3))
    z = 0.2 + 14.4 * fraction
    x = 0.32 * math.cos(z * 0.36 + phase)
    y = -1.09 - 0.1 * math.sin(z * 0.67)
    yaw = -0.095 * math.sin(z * 0.36 + phase) + 0.03 * math.cos(z * 0.6)
    c, s = math.cos(yaw), math.sin(yaw)
    return transform(np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), (x, y, z))


def intersections(field, camera, pose):
    """Find the nearest crossing in each vertical slice of a sampled terrain.

    No pitch or roll is used, so every row in a column shares its horizontal
    ray direction. Within a depth step, inverse depth is linear in image row.
    """
    if not np.array_equal(pose[1, :3], [0, 1, 0]):
        raise ValueError("level camera required")
    f, h, w = camera.f_px, camera.height, camera.width
    u = (np.arange(w, dtype=np.float32) - camera.cx_px) / f
    rx = pose[0, 0] * u + pose[0, 2]
    rz = pose[2, 0] * u + pose[2, 2]
    depth = np.r_[0.53:9:0.016, 9:20:0.023, 20:47:0.04].astype(np.float32)
    elevation = field.elevation(
        pose[0, 3] + depth[:, None] * rx, pose[2, 3] + depth[:, None] * rz
    )
    v = (camera.cy_px - (pose[1, 3] + elevation) * (f / depth)[:, None]).T.copy()
    silhouette = np.minimum.accumulate(v, axis=1)
    row = np.arange(h, dtype=np.float32)
    crossing = np.stack([np.searchsorted(-col, -row) for col in silhouette], axis=1)
    i = np.clip(crossing, 1, len(depth) - 1)
    cols = np.arange(w)
    a, b = v[cols, i - 1], v[cols, i]
    weight = np.clip((a - row[:, None]) / np.maximum(a - b, 1e-6), 0, 1)
    inv = (1 - weight) / depth[i - 1] + weight / depth[i]
    visible = (crossing > 0) & (crossing < len(depth))
    d = np.where(visible, inv * (f * camera.baseline_m), 0)
    return d, pose[0, 3] + rx / inv, pose[2, 3] + rz / inv


def picture(field, camera, pose):
    d, x, z = intersections(field, camera, pose)
    u, v = (x - X0) / CELL, (z - Z0) / CELL
    color = cv.remap(field.albedo, u, v, cv.INTER_LINEAR).astype(np.float32)
    solid = boulders.overlay(camera, pose, field.rocks, d, x, z, color)
    distance = np.minimum(47, camera.f_px * camera.baseline_m / np.maximum(d, 0.1))
    rows = np.arange(camera.height, dtype=np.float32)[:, None]
    elevation = -pose[1, 3] - (rows - camera.cy_px) * distance / camera.f_px

    # Blend texture projections by the visible surface normal. A horizontal
    # projection alone stretches detail across near-vertical outcrops.
    def gradient(value):
        return (cv.Sobel(value, cv.CV_32F, 1, 0), cv.Sobel(value, cv.CV_32F, 0, 1))

    def cross(a, b):
        return (a[0] * b[1] - a[1] * b[0]) ** 2

    dx, dy, dz = map(gradient, (x, elevation, z))
    nx, ny, nz = cross(dy, dz), cross(dx, dz), cross(dx, dy)
    norm = np.maximum(np.sqrt(nx**2 + ny**2 + nz**2), 1e-10)

    def grain(a, b):
        return cv.remap(field.dust, a, b, cv.INTER_CUBIC, borderMode=cv.BORDER_WRAP)

    def mineral(freq):
        return (
            nx * grain(z * freq, elevation * freq + 57)
            + ny * grain(x * freq + 193, z * freq)
            + nz * grain(x * freq, elevation * freq - 316)
        ) / norm

    coarse = mineral(8)
    medium = mineral(33)
    fine = mineral(106)
    stripe = np.cos(34 * elevation + 1.7 * z + 2.3 * x + 0.48 * coarse)
    grit = (
        coarse * 7
        + medium * np.minimum(10, 112 / distance)
        + fine * np.minimum(12, 47 / distance)
        + np.clip(elevation + 0.15, 0, 1) * stripe * 6.5
    )
    color += (grit * np.clip(color[:, :, 0] / 120, 0.42, 1.1))[:, :, None]
    gap = np.maximum(0, elevation - field.elevation(x, z))
    color *= np.where(solid, 0.7 + np.clip(gap * 2.7, 0, 0.3), 1)[:, :, None]
    haze = 1 - np.exp(-0.020 * np.maximum(distance - 2.0, 0))
    sky = np.clip(rows / camera.cy_px, 0, 1)
    # At infinity, both rectified eyes see exactly the same angular radiance.
    column = np.arange(camera.width, dtype=np.float32)
    az = np.arctan((column - camera.cx_px) / camera.f_px)
    yaw = math.atan2(pose[0, 2], pose[2, 2])
    u = 30 * (az + yaw + 1.8) + 0.015 * rows
    v = 0.1 * rows + np.sin(az + yaw)
    wisps = grain(0.17 * u, 1.6 * v + 0.13 * u) + 0.45 * grain(0.52 * u, 4.2 * v)
    mist = np.clip((wisps - 0.38) * 0.082, 0, 0.15)
    for channel, (top, horizon) in enumerate(((34, 242), (85, 220), (139, 197))):
        clear = top + (horizon - top) * sky**0.97
        air = clear + (255 - clear) * mist
        surface = color[:, :, channel] * (1 - haze) + horizon * haze
        color[:, :, channel] = np.where(d > 0, surface, air)
    return np.rint(np.clip(color, 0, 255)).astype(np.uint8), d


def expose(rgb, camera, rng, right):
    """A mild fixed lens difference and fresh read noise for each shutter."""
    y, x = np.indices(camera.shape, np.float32)
    r2 = ((x - camera.cx_px) ** 2 + (y - camera.cy_px) ** 2) / camera.f_px**2
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype(np.float32)
    gray = cv.GaussianBlur(gray, (3, 3), 0.54 if right else 0.48)
    gray *= (1.022 - 0.09 * r2) if right else (1 - 0.11 * r2)
    gray += rng.standard_normal(camera.shape, dtype=np.float32) * 1.2
    return np.rint(np.clip(gray, 0, 255)).astype(np.uint8)


@dataclass(frozen=True)
class Reference:
    pose: np.ndarray
    rgb: np.ndarray
    left_d: np.ndarray
    right_d: np.ndarray


def frames(seed=DEMO, count=84, camera=CAMERA):
    if not 2 <= count <= 512:
        raise ValueError("invalid synthetic sequence length")
    field = terrain(seed)
    rng = np.random.default_rng(seed + 6907)
    for index in range(count):
        pose = track(seed, index / (count - 1))
        right_pose = pose.copy()
        right_pose[:3, 3] += camera.baseline_m * pose[:3, 0]
        left, a = picture(field, camera, pose)
        right, b = picture(field, camera, right_pose)
        pair = Images(
            camera, expose(left, camera, rng, False), expose(right, camera, rng, True)
        )
        yield index, 200_000 * index, pair, Reference(pose, left, a, b)
