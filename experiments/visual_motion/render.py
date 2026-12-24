"""Render rectified virtual grayscale pairs against the articulated contact scene.

The image processor receives pixels and a fixed nominal calibration. Ray
distances, chassis state and procedural texture coordinates stay on this side.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache

import cv2
import mujoco as mj
import numpy as np

from rover_replay.records import natural
from stereo_quality.data import Stereo, Images
from terrain_forecast import sensor as S

HEIGHT, WIDTH = S.SHAPE
CAM = Stereo(
    WIDTH,
    HEIGHT,
    S.RIG.camera.fx / S.STRIDE,
    (S.RIG.camera.cx - 1) / S.STRIDE,
    (S.RIG.camera.cy - 1) / S.STRIDE,
    0.0,
    S.BASELINE,
    32,
)
MATERIALS = ("gravel", "dust", "bands", "blank")
TILE = 768
SCALE_M = 5.8


@dataclass(frozen=True)
class Exposure:
    mount: S.Noise = S.Noise()
    material: str = "gravel"
    noise: float = 1.7
    blur: float = 0.55
    contrast: float = 1.0
    flicker: float = 0.025
    stereo_gain: float = 1.0
    vertical_error: float = 0.0

    def __post_init__(self):
        if (
            not isinstance(self.mount, S.Noise)
            or self.material not in MATERIALS
            or not 0 <= self.noise <= 24.0
            or not 0.1 <= self.blur <= 3.0
            or not 0 <= self.contrast <= 2
            or not 0 <= self.flicker <= 0.3
            or not 0.6 <= self.stereo_gain <= 1.4
            or not abs(self.vertical_error) <= 2.0
        ):
            raise ValueError("invalid camera fixture")


def surface(seed, material):
    """Fixed ground reflectance in world coordinates with several spatial scales."""
    if material not in MATERIALS:
        raise ValueError("unknown texture")
    rng = np.random.default_rng(natural(seed, 0, 2**32 - 1))

    def band(width):
        a = rng.standard_normal((width, width), dtype=np.float32)
        return cv2.resize(a, (TILE, TILE), interpolation=cv2.INTER_CUBIC)

    if material == "blank":
        albedo = np.full((TILE, TILE), 128, np.float32)
    else:
        broad = band(12)
        relief = band(64)
        grain = band(180)
        # Broken high spots and low-contrast fines. This only changes the
        # reflectance. The simulator still integrates the same hard surfaces.
        ridge = cv2.GaussianBlur(
            np.maximum(0.0, grain + 0.32 * relief - 0.5), (5, 5), 1.0
        )
        slope = cv2.Sobel(ridge, cv2.CV_32F, 1, 0, ksize=3) * 0.5 + cv2.Sobel(
            ridge, cv2.CV_32F, 0, 1, ksize=3
        )
        shade = 12 * relief + 13 * grain + 22 * band(384) + 17 * band(TILE) + 12 * slope
        if material == "dust":
            shade = shade * 0.16 + 8 * relief
        if material == "bands":
            a = rng.uniform(-np.pi, np.pi)
            y, x = np.ogrid[:TILE, :TILE]
            stripe = np.cos(
                (np.cos(a) * x + np.sin(a) * y) * 2 * np.pi / rng.uniform(10, 24)
            )
            shade = 0.24 * shade + 42 * stripe.astype("f4")
        albedo = (126.0 + 10.0 * broad + shade).clip(14.0, 240.0)
    return tuple(
        np.ascontiguousarray(cv2.GaussianBlur(albedo, (0, 0), s), dtype="f4")
        for s in (0.45, 1.35, 3.6)
    )


@lru_cache(maxsize=1)
def directions():
    rays = S.rays()
    unit = rays / np.linalg.norm(rays, axis=2, keepdims=True)
    vignette = np.exp(-0.13 * np.square(rays[:, :, :2]).sum(2)).astype("f4")
    unit.flags.writeable = False
    vignette.flags.writeable = False
    return unit, vignette


@dataclass(frozen=True)
class Field:
    point: np.ndarray
    which: np.ndarray
    axial: np.ndarray


def cast(rig, origin, rotation):
    """Closest visible fixture primitive on each ray, including self-occlusion."""
    unit, _ = directions()
    world = np.ascontiguousarray(unit @ rotation.T)
    n = HEIGHT * WIDTH
    geom = np.empty(n, np.int32)
    distance = np.empty(n)
    mj.mj_multiRay(
        rig.model,
        rig.data,
        np.ascontiguousarray(origin),
        world.ravel(),
        None,
        1,
        -1,
        geom,
        distance,
        n,
        12.0,
    )
    distance = distance.reshape(S.SHAPE)
    return Field(
        (origin + world * distance[:, :, None]).astype("f4"),
        geom.reshape(S.SHAPE),
        distance * unit[:, :, 2],
    )


def paint(rig, field, tiles, material):
    xyz = field.point
    depth = field.axial
    idx = field.which
    outside = idx < 0
    # Geometry indices refer to rigid boxes and a plane in world space.
    world = rig.model.geom_bodyid[idx.clip(min=0)] == 0
    top = world & (idx > 0)
    u = (xyz[:, :, 0] + 0.621 * xyz[:, :, 2]) * (TILE / SCALE_M)
    v = (xyz[:, :, 1] + 0.381 * xyz[:, :, 2]) * (TILE / SCALE_M)
    z = depth.astype("f4")

    def sample(level):
        return cv2.remap(
            tiles[level], u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP
        )

    a = sample(0)
    mid = sample(1)
    grey = a + (mid - a) * np.clip((z - 0.8) / 1.3, 0.0, 1.0)
    grey += (sample(2) - mid) * np.clip((z - 2.1) / 2.0, 0.0, 1.0)
    if material != "blank":
        for i, p in enumerate(rig.scene.patches):
            face = top & (idx == i + 1)
            wall = face & (xyz[:, :, 2] < p.height - 0.0002)
            grey[face] += 11.0
            grey[wall] *= 0.69
            # A soft contact shadow in fixed world coordinates.
            occluded = (
                (idx == 0)
                & (abs(xyz[:, :, 0] - p.x - 0.48 * p.height) < p.half_length)
                & (abs(xyz[:, :, 1] - p.y + 0.4 * p.height) < p.half_width)
            )
            grey[occluded] *= 0.77
    grey[~world] = 37.0
    grey[outside] = 155.0
    return grey


class Renderer:
    def __init__(self, seed, exposure=Exposure()):
        self.seed = natural(seed, 0, 2**32 - 1)
        self.exposure = exposure
        self.tiles = surface(seed, exposure.material)

    def capture(self, rig, index):
        """Exact exposure at the supplied state. No look-ahead or flow input."""
        e = self.exposure
        left, right, rotation = S.optics(rig, e.mount)
        rng = np.random.default_rng([self.seed, 457, natural(index)])
        gain = 1.0 + rng.normal() * e.flicker
        _, vignette = directions()

        def view(eye, right):
            f = cast(rig, eye, rotation)
            a = paint(rig, f, self.tiles, e.material)
            grey = ((a - 128.0) * e.contrast + 128.0) * vignette
            grey = cv2.GaussianBlur(grey, (0, 0), e.blur)
            if right and e.vertical_error:
                grey = cv2.warpAffine(
                    grey,
                    np.array([[1, 0, 0], [0, 1, e.vertical_error]], float),
                    (WIDTH, HEIGHT),
                    borderMode=cv2.BORDER_REPLICATE,
                )
            grey *= gain * (e.stereo_gain if right else 1.0)
            if e.noise:
                grey += rng.standard_normal(S.SHAPE, dtype=np.float32) * e.noise
            return np.rint(grey).clip(0.0, 255.0).astype("u1")

        return Images(CAM, view(left, False), view(right, True))
