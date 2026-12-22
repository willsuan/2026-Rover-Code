"""Small pinhole renderer for stationary vertical practice posts, with axial depth."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import cv2 as cv
import numpy as np

from perception.post_observation import Camera

from .clock import Stamp
from .geometry import Pose
from .records import finite, natural


@dataclass(frozen=True, slots=True)
class Rig:
    camera: Camera = Camera(640, 400, 552.0, 552.0, 319.5, 199.5)
    mount: Pose = Pose(0.30, 0.035, 0.0)
    height_m: float = 0.89
    calibration: str = "fixture-v1"


@dataclass(frozen=True, slots=True)
class Post:
    east: float
    north: float
    height_m: float
    yaw: float
    marker_id: int
    face_m: float = 0.2

    def __post_init__(self):
        natural(self.marker_id, 0, 49)
        if (
            not finite(self.east, self.north, self.height_m, self.yaw, self.face_m)
            or self.face_m <= 0
        ):
            raise ValueError("invalid fixture")


@dataclass(frozen=True, slots=True)
class RGBD:
    stamp: Stamp
    depth_stamp: Stamp
    seq: int
    calibration: str
    camera: Camera
    gray: np.ndarray
    depth: np.ndarray


@lru_cache(maxsize=50)
def _tile(marker_id: int):
    aruco = cv.aruco
    d = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    if hasattr(aruco, "generateImageMarker"):
        image = aruco.generateImageMarker(d, marker_id, 144)
    else:
        image = aruco.drawMarker(d, marker_id, 144)
    return np.pad(image, 24, constant_values=255)


def render(
    rig: Rig,
    base: Pose,
    posts: tuple[Post, ...],
    stamp: Stamp,
    seq: int,
    rng,
    *,
    brightness: float = 1.0,
    occluded: bool = False,
    range_bias: float = 0.0,
    noise_m: float = 0.0025,
) -> RGBD:
    """Render visible faces with perspective, subpixel coverage and a z buffer."""
    camera = rig.camera
    h, w = camera.height, camera.width
    mount = base.compose(rig.mount)
    depth = np.full((h, w), np.inf, np.float32)
    gray = np.full((h, w), 161, np.uint8)
    c, s = math.cos(mount.yaw), math.sin(mount.yaw)
    for post in posts:
        apothem = post.face_m / (2 * math.sqrt(3))
        for k in range(3):
            theta = post.yaw + k * math.tau / 3
            nx, ny = math.cos(theta), math.sin(theta)
            fx, fy = post.east + nx * apothem, post.north + ny * apothem
            dot = nx * (fx - mount.x) + ny * (fy - mount.y)
            if dot >= -0.001:
                continue
            vertices = []
            for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1)):
                along = a * post.face_m * 0.5
                z, left = mount.local(fx - ny * along, fy + nx * along)
                if z < 0.08:
                    break
                down = rig.height_m - post.height_m - b * post.face_m * 0.5
                vertices.append(
                    [camera.cx - camera.fx * left / z, camera.cy + camera.fy * down / z]
                )
            if len(vertices) != 4:
                continue
            dst = np.asarray(vertices, np.float32)
            x0, y0 = np.maximum(0, np.floor(dst.min(axis=0)).astype(int) - 2)
            x1, y1 = np.minimum((w, h), np.ceil(dst.max(axis=0)).astype(int) + 3)
            if x1 <= x0 or y1 <= y0:
                continue
            section = np.s_[y0:y1, x0:x1]
            u, v = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
            rays = (u - camera.cx) / camera.fx
            denom = nx * c + ny * s + (nx * s - ny * c) * rays
            z = np.divide(
                dot, denom, out=np.full_like(denom, np.inf), where=denom < -0.001
            )
            poly = dst - np.array([x0, y0], np.float32)
            mask = np.zeros(z.shape, np.uint8)
            cv.fillConvexPoly(mask, np.rint(poly * 16).astype(np.int32), 1, shift=4)
            closer = (mask != 0) & (depth[section] > z)
            if not closer.any():
                continue
            source = (
                np.array([[0, 0], [192, 0], [192, 192], [0, 192]], np.float32) - 0.5
            )
            hi = (poly + 0.5) * 3 - 0.5
            proj = cv.getPerspectiveTransform(source, hi)
            image = cv.warpPerspective(
                _tile(post.marker_id),
                proj,
                (int(3 * (x1 - x0)), int(3 * (y1 - y0))),
                flags=cv.INTER_LINEAR,
                borderValue=255,
            )
            image = cv.resize(
                image, (int(x1 - x0), int(y1 - y0)), interpolation=cv.INTER_AREA
            )
            image = (14.0 + 0.86 * image) * brightness
            gray[section][closer] = np.clip(
                image[closer] + rng.normal(0.0, 1.3, closer.sum()), 0, 255
            )
            depth[section][closer] = z[closer]
    ok = np.isfinite(depth)
    depth[ok] += rng.normal(range_bias, noise_m, ok.sum()).astype(np.float32)
    depth[~ok] = np.nan
    if occluded:
        gray[ok] = 77
        depth[ok] = np.nan
    return RGBD(stamp, stamp, natural(seq, 1), rig.calibration, camera, gray, depth)
