"""Generate registered binocular weather and camera effects in an original quarry.

Only the simulator reads the camera poses and surface depths here. The predictor
takes measured grayscale frames through a separate API.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from stereo_quality.data import Images, Stereo
from .. import quarry
from . import ENVIRONMENTS, LENGTH


@dataclass(frozen=True)
class Exposure:
    pair: Images
    color: np.ndarray  # Left display before the final grayscale sensor response.


@dataclass(frozen=True)
class Fields:
    gain: np.ndarray
    transmission: np.ndarray


@dataclass(frozen=True)
class Eye:
    rgb: np.ndarray
    disparity: np.ndarray
    fields: Fields


@dataclass(frozen=True)
class Weather:
    """All clip-level randomness. One set is shared by both cameras."""

    seed: int
    start: int
    test: bool
    texture: np.ndarray
    wind: float
    shade: float
    dust: float
    airlight: np.ndarray
    occlusion: np.ndarray
    column: int
    blur: float
    noise: float

    @classmethod
    def draw(cls, camera, seed, start, test):
        rng = np.random.default_rng([6761, seed, start])
        u = rng.uniform
        y, x = np.indices(camera.shape, np.float32)
        center = (u(0.22, 0.78), u(0.42, 0.8))
        width, height = (0.13, 0.19) if test else (0.08, 0.12)
        a = (x / camera.width - center[0]) / width
        b = (y / camera.height - center[1]) / height
        stain = np.exp(-0.5 * ((a + 0.48 * b) ** 2 + b**2))
        return cls(
            seed,
            start,
            test,
            rng.standard_normal((256, 256), dtype=np.float32),
            u(0.7, 1.9),
            u(0.64, 0.79) if test else u(0.33, 0.57),
            u(0.069, 0.101) if test else u(0.025, 0.055),
            np.array([u(222, 243), u(177, 208), u(132, 167)], np.float32),
            np.clip(stain * 1.06, 0, 1)[:, :, None],
            int(u(0.20, 0.79) * camera.width),
            u(0.95, 1.21) if test else u(0.6, 0.91),
            u(4.2, 5.5) if test else u(1.8, 3.6),
        )

    def fields(self, camera, pose, disparity, elapsed_s):
        """Material is static, shadows advect, and dust depends on slant range."""
        y, x = np.indices(camera.shape, np.float32)
        u = (x - camera.cx_px) / camera.f_px
        v = (y - camera.cy_px) / camera.f_px
        hit = disparity > 0
        depth = np.where(
            hit, camera.f_px * camera.baseline_m / np.maximum(disparity, 0.1), 47.0
        )
        # Quarry cameras have yaw and translation only. Project each pixel
        # from its own optical centre. Identical world points must get equal gains.
        x = pose[0, 3] + depth * (pose[0, 0] * u + pose[0, 2])
        z = pose[2, 3] + depth * (pose[2, 0] * u + pose[2, 2])
        h = -(pose[1, 3] + depth * v)

        def sample(a, b):
            return cv.remap(
                self.texture,
                a.astype(np.float32, copy=False),
                b.astype(np.float32, copy=False),
                cv.INTER_CUBIC,
                borderMode=cv.BORDER_WRAP,
            )

        rock = sample(3 * x - 2 * h, 4 * z + h)
        beds = np.sin(17 * h + 0.8 * x + 1.1 * z + 0.6 * rock)
        material = np.clip(1 + 0.095 * rock + 0.055 * beds, 0.6, 1.4)
        # Project advancing cloud cover down the approximate light direction.
        a = x - 1.22 * h - self.wind * elapsed_s
        b = z - 0.61 * h - 0.31 * self.wind * elapsed_s
        clouds = sample(0.33 * a, 0.33 * b) + 0.26 * sample(1.35 * a + 56, 1.35 * b)
        shadow = np.clip(0.58 + 1.2 * clouds, 0, 1)
        gain = np.where(hit, material * (1.09 - self.shade * shadow), 1)
        distance = depth * np.sqrt(1 + u * u + v * v)
        transmission = np.exp(-self.dust * distance)
        return Fields(gain.astype(np.float32), transmission.astype(np.float32))

    def sensor(self, color, index, right):
        if not right:
            if self.test and index - self.start == LENGTH // 2:
                return np.zeros_like(color)
            blurred = cv.GaussianBlur(color, (23, 23), 5)
            stain = 0.29 * blurred + np.array([61, 36, 22], np.float32)
            color = color + (stain - color) * self.occlusion
        color = cv.GaussianBlur(color, (7, 7), self.blur)
        rng = np.random.default_rng([5987, self.seed, index, int(right)])
        color += (
            self.noise
            * rng.standard_normal(color.shape[:2], dtype=np.float32)[:, :, None]
        )
        if not right:
            width = 5 if self.test else 2
            color[:, self.column : self.column + width] = 0
        return color

    def image(self, eye, index, right, environment, spatial):
        if environment not in ENVIRONMENTS:
            raise ValueError("unknown camera intervention")
        if environment == "clean":
            return eye.rgb
        color = eye.rgb.astype(np.float32)
        if environment in ("lighting", "compound"):
            gain = eye.fields.gain
            color *= gain[:, :, None] if spatial else float(gain.mean())
        if environment in ("haze", "compound"):
            transmission = eye.fields.transmission
            t = transmission[:, :, None] if spatial else float(transmission.mean())
            color = self.airlight + (color - self.airlight) * t
        if environment in ("sensor", "compound"):
            color = self.sensor(color, index, right)
        return np.rint(np.clip(color, 0, 255)).astype(np.uint8)


@dataclass(frozen=True)
class Frame:
    camera: Stereo
    weather: Weather
    index: int
    pose: np.ndarray
    left: Eye
    right: Eye

    def capture(self, environment, *, spatial=True):
        """Both eyes share environmental effects but have independent read noise."""
        left = self.weather.image(self.left, self.index, False, environment, spatial)
        right = self.weather.image(self.right, self.index, True, environment, spatial)
        rng = np.random.default_rng([1361, self.weather.seed, self.index])
        pair = Images(
            self.camera,
            quarry.expose(left, self.camera, rng, False),
            quarry.expose(right, self.camera, rng, True),
        )
        if (
            self.weather.test
            and environment in ("sensor", "compound")
            and self.index - self.weather.start == LENGTH // 2
        ):
            # Complete readout loss occurs after the analog sensor effects.
            pair = Images(self.camera, np.zeros_like(pair.left), pair.right)
        return Exposure(pair, left)


def sequence(field, seed, start, *, test, count=LENGTH, camera=quarry.CAMERA):
    if start < 0 or count < 2 or start + count > 84:
        raise ValueError("invalid camera window")
    weather = Weather.draw(camera, seed, start, test)
    for index in range(start, start + count):
        pose = quarry.track(seed, index / 83)
        right_pose = pose.copy()
        right_pose[:3, 3] += camera.baseline_m * pose[:3, 0]

        def camera_eye(pose):
            color, disparity = quarry.picture(field, camera, pose)
            layers = weather.fields(camera, pose, disparity, 0.2 * (index - start))
            return Eye(color, disparity, layers)

        yield Frame(
            camera, weather, index, pose, camera_eye(pose), camera_eye(right_pose)
        )
