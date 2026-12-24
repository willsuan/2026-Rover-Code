"""Rectify a stationary RGB-D pair to gravity using an offline mount survey.

Depth is axial Z on both sides of the warp. Gravity at rest is an additional
measurement. The caller must independently establish rest and bound the
uncertainty in the pose, height, acceleration and timing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np

from perception.post_observation import Camera
from . import mount
from .camera import Rig, RGBD
from .clock import Stamp
from .geometry import Pose
from .records import digest, finite, identifier, natural

LEVEL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
LEVEL.flags.writeable = False


@dataclass(frozen=True, slots=True)
class Up:
    """Accelerometer specific force at rest in base_link axes, m/s²."""

    stamp: Stamp
    xyz: tuple[float, float, float]

    def horizontal(self):
        if len(self.xyz) != 3 or not finite(*self.xyz):
            raise ValueError("gravity")
        length = math.hypot(*self.xyz)
        if not 9.48 <= length <= 10.13:
            raise ValueError("gravity")
        up = np.asarray(self.xyz) / length
        if up[2] < math.cos(0.35):
            raise ValueError("inclination")
        forward = np.array([1.0, 0.0, 0.0]) - up[0] * up
        forward /= np.linalg.norm(forward)
        # Body to the gravity-aligned frame. Preserve the heading of +x.
        return np.vstack([forward, np.cross(up, forward), up])


@dataclass(frozen=True, slots=True)
class Leveled:
    image: RGBD
    optical_origin: Pose  # horizontal offset in local, gravity-aligned body axes
    height_m: float  # height estimate above the assumed local plane
    up_stamp: Stamp


def warp(raw, rotation, K, inverse, rx, ry):
    """Sample the nearest original range. Never average across a depth edge."""
    H = K @ rotation @ inverse
    dims = (raw.camera.width, raw.camera.height)
    gray = cv.warpPerspective(raw.gray, H, dims, flags=cv.INTER_LINEAR, borderValue=127)
    a, b, c = rotation[2]
    multiplier = a * rx + b * ry + c
    valid = (
        (multiplier > 0.10)
        & np.isfinite(raw.depth)
        & (raw.depth > 0.0)
        & (raw.depth <= 25.0)
    )
    transformed = np.full(raw.depth.shape, np.nan, dtype=np.float32)
    np.multiply(raw.depth, multiplier, out=transformed, where=valid)
    depth = cv.warpPerspective(
        transformed, H, dims, flags=cv.INTER_NEAREST, borderValue=float("nan")
    )
    return gray, depth


class Horizon:
    """Virtual camera at the actual optical center. No translation warp."""

    def __init__(self, survey: bytes, base_height_m: float):
        if not finite(base_height_m) or not 0.1 <= base_height_m <= 1.5:
            raise ValueError("base_height")
        fit = mount.solve(survey)
        if not fit["reviewable"] or fit["reference"] != "base_link":
            raise ValueError("mount_review")
        camera = Camera(**fit["camera"])
        if not (160 <= camera.width <= 2048 and 96 <= camera.height <= 1536):
            raise ValueError("camera_size")
        T = np.asarray(fit["reference_from_optical"])
        if (
            T[0, 2] < math.cos(0.55)
            or T[2, 1] > -math.cos(0.55)
            or np.linalg.norm(T[:3, 3]) > 1.5
        ):
            raise ValueError("mount_direction")
        T.flags.writeable = False
        self.rotation = T[:3, :3]
        self.offset = T[:3, 3]
        self.serial = identifier(fit["serial"])
        self.raw_calibration = identifier(fit["calibration"])
        self.scope = fit["origin"]
        self.base_height_m = float(base_height_m)
        self.identity = digest(
            b"horizon-v1\0" + self.base_height_m.hex().encode() + b"\0" + survey
        )
        self.rig = Rig(
            camera,
            Pose(0.0, 0.0, 0.0),
            float(base_height_m + self.offset[2]),
            self.identity,
        )
        self.K = camera.matrix()
        self.inverse = np.linalg.inv(self.K)
        self.rx = (np.arange(camera.width, dtype=np.float32) - camera.cx) / camera.fx
        self.ry = (
            (np.arange(camera.height, dtype=np.float32) - camera.cy) / camera.fy
        )[:, None]

    def level(self, raw: RGBD, serial: str, up: Up, *, now: int, epoch: int):
        if (
            serial != self.serial
            or raw.calibration != self.raw_calibration
            or raw.camera != self.rig.camera
        ):
            raise ValueError("calibration")
        natural(raw.seq, 1)
        a, b, g = raw.stamp, raw.depth_stamp, up.stamp
        if max(t.age(now, epoch) for t in (a, b, g)) >= 200:
            raise ValueError("expired")
        if any(abs(a.ms - t.ms) + a.error_ms + t.error_ms > 10 for t in (b, g)):
            raise ValueError("gravity_or_depth_skew")
        if a.error_ms + b.error_ms > 2:
            raise ValueError("pair")
        dims = (raw.camera.height, raw.camera.width)
        if (
            raw.gray.shape != dims
            or raw.depth.shape != dims
            or raw.gray.dtype != np.uint8
            or raw.depth.dtype not in (np.float32, np.float64)
        ):
            raise ValueError("rgbd_format")
        horizontal = up.horizontal()
        rotation = LEVEL.T @ horizontal @ self.rotation
        if rotation[2, 2] < math.cos(0.65):
            raise ValueError("optical_tilt")
        gray, depth = warp(raw, rotation, self.K, self.inverse, self.rx, self.ry)
        observation = RGBD(a, b, raw.seq, self.identity, raw.camera, gray, depth)
        x, y, z = horizontal @ self.offset
        return Leveled(
            observation, Pose(float(x), float(y), 0.0), float(z + self.base_height_m), g
        )
