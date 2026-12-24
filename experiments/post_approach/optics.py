"""Independent 3-D projection of registered virtual tags at saved chassis poses.

For a plane visible to both eyes of a rectified pair the z buffer stores
quantized noisy disparity converted back to left optical Z. A convex prism
can hide an entire second face from the other eye. Terrain, clutter and
chassis occlusion of the marker are outside this camera fixture.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import cv2 as cv
import mujoco as mj
import numpy as np

from perception.post_observation import Camera
from rover_replay.camera import Post, RGBD, _tile
from rover_replay.clock import Stamp
from rover_replay.horizon import Horizon, LEVEL
from rover_replay.mount import PoseFit
from rover_replay.virtual_survey import generate

BASE_HEIGHT = 0.416
BASELINE = 0.12
NAMES = ("narrow", "wide", "crop")


@dataclass(frozen=True)
class Device:
    name: str
    camera: Camera
    serial: str
    calibration: str
    mount: PoseFit
    survey: bytes
    horizon: Horizon


@lru_cache(maxsize=3)
def lens(name):
    """Two lens and position choices, plus a center crop of the wider view."""
    if name not in NAMES:
        raise ValueError("terminal camera")
    x, h, f = (0.30, 0.89, 552.0) if name == "narrow" else (0.04, 1.0, 318.0)
    k = Camera(640, 400, f, f, 319.5, 199.5)
    if name == "crop":
        # Use the calibrated center of a hypothetical full-resolution readout.
        k = Camera(960, 540, 954.0, 954.0, 479.5, 269.5)
    position = np.array([x, 0.035, h - BASE_HEIGHT])
    # A fixed small misalignment measured by the static panel survey.
    rotation = cv.Rodrigues(np.array([0.012, 0.015, -0.006]))[0] @ LEVEL
    position.flags.writeable = rotation.flags.writeable = False
    mount = PoseFit(rotation, position)
    serial = "terminal-" + name
    calibration = name + "-v1"
    survey = generate(k, mount, serial=serial, calibration=calibration, seed=50239)
    return Device(
        name, k, serial, calibration, mount, survey, Horizon(survey, BASE_HEIGHT)
    )


@dataclass(frozen=True)
class Exposure:
    brightness: float = 1.0
    sigma_px: float = 0.105
    missing: float = 0.035
    bias_px: float = 0.0
    blur_px: float = 0.42

    def __post_init__(self):
        if not (
            0.1 <= self.brightness <= 2.0
            and 0 <= self.sigma_px <= 2.0
            and 0 <= self.missing <= 1.0
            and abs(self.bias_px) <= 6.0
            and 0 <= self.blur_px <= 2.0
        ):
            raise ValueError("exposure parameters")


def chassis(qpos):
    q = np.asarray(qpos)
    if (
        q.ndim != 1
        or len(q) < 7
        or not np.isfinite(q).all()
        or abs(np.linalg.norm(q[3:7]) - 1.0) > 1.0e-6
    ):
        raise ValueError("camera chassis state")
    result = np.empty(9)
    mj.mju_quat2Mat(result, np.ascontiguousarray(q[3:7], float))
    return result.reshape(3, 3)


def project(eye, world, normal, vertices, k):
    """Project a vertical square into the actual tilted left eye."""
    local = (vertices - eye) @ world
    if (local[:, 2] < 0.08).any():
        return
    pixels = local @ k.matrix().T
    uv = pixels[:, :2] / pixels[:, 2:]
    left, top = np.maximum(0, np.floor(uv.min(0)).astype(int) - 2)
    right, bottom = np.minimum([k.width, k.height], np.ceil(uv.max(0)).astype(int) + 3)
    if right <= left or bottom <= top:
        return
    # Solve the face plane along each viewing ray at its native pixel center.
    local_n = world.T @ normal
    v, u = np.ogrid[top:bottom, left:right]
    denom = (u - k.cx) / k.fx * local_n[0] + (v - k.cy) / k.fy * local_n[1] + local_n[2]
    depth = np.divide(
        local[0] @ local_n, denom, out=np.full_like(denom, np.inf), where=denom < -0.001
    )
    poly = np.asarray(uv - [left, top], np.float32)
    mask = np.zeros(depth.shape, "u1")
    cv.fillConvexPoly(mask, np.rint(poly * 16).astype("i4"), 1, shift=4)
    return (
        np.s_[top:bottom, left:right],
        poly,
        depth,
        (mask != 0) & (depth > 0) & np.isfinite(depth),
    )


def texture(marker_id, poly, shape):
    # The padded ArUco tile spans the entire 200 mm square including the
    # 25 mm white rim. Integrate a 3x3 grid in every native pixel.
    tile = _tile(marker_id)
    height, width = tile.shape
    src = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32) - 0.5
    H = cv.getPerspectiveTransform(src, (poly + 0.5) * 3 - 0.5)
    full = cv.warpPerspective(
        tile, H, (3 * shape[1], 3 * shape[0]), flags=cv.INTER_LINEAR, borderValue=255
    )
    return cv.resize(full, (shape[1], shape[0]), interpolation=cv.INTER_AREA)


def raster(device, qpos, posts):
    k = device.camera
    R = chassis(qpos)
    center = qpos[:3] + R @ device.mount.position
    world = R @ device.mount.rotation
    other = center + BASELINE * world[:, 0]
    depth = np.full((k.height, k.width), np.inf, np.float32)
    gray = np.full(depth.shape, 161, np.uint8)
    shared = np.zeros(depth.shape, bool)
    for post in posts:
        if not isinstance(post, Post):
            raise ValueError("expected virtual post")
        origin = np.array([post.east, post.north, post.height_m])
        for i in range(3):
            yaw = post.yaw + i * math.tau / 3
            n = np.array([math.cos(yaw), math.sin(yaw), 0.0])
            a = np.array([-n[1], n[0], 0.0]) * post.face_m * 0.5
            b = np.array([0.0, 0.0, 0.5 * post.face_m])
            plane = origin + n * (post.face_m / (2 * math.sqrt(3)))
            if (plane - center) @ n >= -0.001:
                continue
            vertices = plane + np.array([-a + b, a + b, a - b, -a - b])
            face = project(center, world, n, vertices, k)
            if face is None:
                continue
            roi, poly, z, mask = face
            mask &= z < depth[roi]
            if not mask.any():
                continue
            gray[roi][mask] = texture(post.marker_id, poly, z.shape)[mask]
            depth[roi][mask] = z[mask]
            shared[roi][mask] = bool((plane - other) @ n < -0.001)
    return gray, depth, shared


def capture(
    device: Device, qpos, posts, stamp: Stamp, seq: int, rng, exposure=Exposure()
):
    gray, z, shared = raster(device, qpos, posts)
    visible = np.isfinite(z)
    count = int(visible.sum())
    tex = (14.0 + 0.86 * gray[visible]) * exposure.brightness
    gray[visible] = np.clip(tex + rng.normal(0.0, 1.7, count), 0, 255).astype("u1")
    if exposure.blur_px > 0.0:
        gray = cv.GaussianBlur(gray, (5, 5), exposure.blur_px)
    depth = np.full(gray.shape, np.nan, np.float32)
    s = device.camera.fx * BASELINE
    y, x = np.nonzero(shared)
    ideal = s / z[y, x]
    disparity = (
        np.rint(
            (ideal + rng.normal(exposure.bias_px, exposure.sigma_px, len(x))) * 16.0
        )
        / 16.0
    )
    ok = (ideal <= x) & (disparity > 0.0) & (rng.random(len(x)) >= exposure.missing)
    depth[y[ok], x[ok]] = s / disparity[ok]
    return RGBD(stamp, stamp, seq, device.calibration, device.camera, gray, depth)
