"""Independent views through the two physical camera centers of one simulation."""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import cv2 as cv
import numpy as np
from terrain_forecast import sensor

K = sensor.RIG.camera
SIZE = (K.height, K.width)
BINS = (96, 60)


@lru_cache(maxsize=2)
def rays(step):
    if step not in (1, 4):
        raise ValueError("full or quarter resolution required")
    y, x = np.mgrid[: K.height : step, : K.width : step]
    mid = (step - 1) * 0.5
    g = np.dstack(((x + mid - K.cx) / K.fx, (y + mid - K.cy) / K.fy, np.ones_like(x)))
    g.flags.writeable = False
    return g


@dataclass(frozen=True)
class World:
    wavelengths: np.ndarray
    phase: np.ndarray
    sun: np.ndarray
    base: np.ndarray
    stone: np.ndarray
    ambient: float
    exposure: float
    detail: float
    grit: np.ndarray

    @classmethod
    def sample(cls, seed):
        rng = np.random.default_rng([seed, 748711])
        directions = rng.uniform(-np.pi, np.pi, 9)
        period = 2 * np.pi / np.geomspace(1.65, 0.024, 9)
        wave = (
            np.column_stack(
                (np.cos(directions), np.sin(directions), rng.uniform(0.35, 1.3, 9))
            )
            * period[:, None]
        )
        sun = np.array(
            [np.cos(directions[0]), np.sin(directions[0]), rng.uniform(0.2, 0.9)]
        )
        soil = np.array([163.0, 135.0, 110.0]) * rng.uniform(0.74, 1.16)
        rock = soil * rng.uniform(0.72, 1.25) * rng.uniform(0.91, 1.10, 3)
        return cls(
            wave,
            rng.uniform(-np.pi, np.pi, 9),
            sun / np.linalg.norm(sun),
            soil,
            rock,
            float(rng.uniform(0.50, 0.82)),
            float(rng.uniform(0.78, 1.24)),
            float(rng.uniform(0.12, 0.34)),
            rng.standard_normal((512, 512), dtype="<f4"),
        )

    def shade(self, points, ray, distance, patches, *, flat=False):
        """Nine spatial scales fixed to the ground under changing perspective."""
        x, y, z = np.moveaxis(points, -1, 0)
        ambient = self.ambient
        light = np.full_like(x, self.sun[2])
        raised = np.zeros_like(x, dtype=bool)
        shadow = np.zeros_like(x, dtype=bool)
        for patch in patches:
            xx = (x - patch.x) / patch.half_length
            yy = (y - patch.y) / patch.half_width
            inside = (
                (abs(xx) <= 1.00001)
                & (abs(yy) <= 1.00001)
                & (z > 1e-6)
                & (z < patch.height + 1e-5)
            )
            raised |= inside
            # Intersect the ray from a ground point toward the light with the box.
            # A shadow belongs on the soil too, and can mislead RGB segmentation.
            lo = np.zeros_like(x)
            hi = np.full_like(x, patch.height / self.sun[2])
            for axis, (offset, half) in enumerate(
                ((x - patch.x, patch.half_length), (y - patch.y, patch.half_width))
            ):
                field = self.sun[axis]
                if abs(field) < 1.0e-9:
                    hi = np.where(np.abs(offset) <= half, hi, -1.0)
                else:
                    left = (-half - offset) / field
                    right = (half - offset) / field
                    lo = np.maximum(lo, np.minimum(left, right))
                    hi = np.minimum(hi, np.maximum(left, right))
            shadow |= (lo < hi) & (abs(z) < 1.0e-7)
            for k, u in enumerate((xx, yy)):
                wall = inside & (abs(u) > 0.99999) & (z < patch.height - 1e-6)
                light[wall] = np.maximum(0, np.sign(u[wall]) * self.sun[k])
        # Chassis color follows its own material. World-space features are never
        # evaluated by the disparity matcher or passed out as depth labels.
        foreground = np.where(raised[..., None], self.stone, self.base)
        panel = (z > 1.0e-5) & ~raised
        foreground[panel] = np.array([75.0, 79.0, 85.0])
        pattern = np.zeros_like(x)
        for k, (q, angle) in enumerate(zip(self.wavelengths, self.phase, strict=True)):
            a = np.sin(q[0] * x + q[1] * y + q[2] * z + angle)
            if k == 0:
                layer = a
            else:
                pattern += a * (0.45 + 0.055 * k) * layer
                layer = a
        light[shadow] = 0.0
        mottled = np.zeros_like(x)
        for scale, amount in ((7.0, 0.25), (31.0, 0.49), (141.0, 0.70), (276.0, 0.82)):
            a = ((x + 0.19 * y + 0.51 * z) * scale).astype("<f4")
            b = ((y - 0.19 * x - 0.37 * z) * scale).astype("<f4")
            grain = cv.remap(
                self.grit, a, b, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP
            )
            mottled += amount * grain
        texture = (0.014 if flat else self.detail) * (
            0.27 * pattern + 0.11 * layer + 0.78 * mottled - 0.6 * (mottled < -1.1)
        )
        shade = (ambient + 0.64 * light) * np.clip(1.0 + texture, 0.4, 1.7)
        shade[panel] = 0.97
        rgb = foreground * shade[..., None]
        haze = np.clip(distance / 23.0, 0.0, 0.62)[..., None]
        sky = np.array([183.0, 204.0, 220.0]) - np.clip(
            ray[..., 2:], 0.0, 1.0
        ) * np.array([115.0, 86.0, 45.0])
        return np.where((distance > 0)[..., None], rgb * (1 - haze) + sky * haze, sky)

    def view(self, rig, noise, *, right=False, step=1, flat=False):
        a, b, rotation = sensor.optics(rig, noise)
        center = b if right else a
        direction = rays(step) @ rotation.T
        distance, length = sensor._cast(rig.model, rig.data, center, direction)
        points = center + direction * (np.maximum(0, distance) / length)[..., None]
        radiance = self.shade(points, direction, distance, rig.scene.patches, flat=flat)
        return np.clip(radiance * self.exposure, 0, 255).astype("<f4")


def capture(image, seed, frame, *, right=False, gain=1.0):
    """Point spread, per-eye shot noise and readout. No access to scene labels."""
    if (
        not isinstance(image, np.ndarray)
        or image.shape not in ((*SIZE, 3), (60, 96, 3))
        or not np.isfinite(image).all()
        or not 0.1 <= gain <= 2
    ):
        raise ValueError("invalid radiance")
    rng = np.random.default_rng([seed, 748729, frame, int(right)])
    signal = cv.GaussianBlur(image, (3, 3), 0.63) if image.shape[:2] == SIZE else image
    signal = signal * gain
    sd = np.sqrt(2.0 + np.maximum(signal, 0) * 0.037)
    values = signal + rng.standard_normal(signal.shape, dtype=np.float32) * sd
    return np.rint(np.clip(values, 0, 255)).astype("u1")
