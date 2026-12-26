"""Small, original perspective views from the actual simulated front camera.

One texture and lighting field is fixed in world coordinates per episode. The
renderer never draws a control, an object ID or a label. The current stereo
observation comes independently from the existing noisy binocular sampler.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from terrain_forecast import sensor

HEIGHT, WIDTH = 60, 96
SMALL = (15, 24)
FRAMES = (25, 50, 75, 100)  # ticks relative to the beginning of either half


@lru_cache(maxsize=2)
def directions(step):
    if step not in (4, 16):
        raise ValueError("render stride")
    k = sensor.RIG.camera
    y, x = np.mgrid[: k.height : step, : k.width : step]
    shift = (step - 1) / 2
    a = np.stack(
        ((x + shift - k.cx) / k.fx, (y + shift - k.cy) / k.fy, np.ones_like(x)), -1
    )
    a.flags.writeable = False
    return a


@dataclass(frozen=True)
class Surface:
    phase: np.ndarray
    stone: np.ndarray
    dust: np.ndarray
    sun: np.ndarray
    gain: float
    contrast: float

    @classmethod
    def draw(cls, seed):
        rng = np.random.default_rng([seed, 5093])
        phi = rng.uniform(-np.pi, np.pi)
        light = rng.uniform(0.3, 1)
        sun = np.array([np.cos(phi), np.sin(phi), light])
        stone = rng.choice(
            [[131, 106, 85], [109, 99, 93], [176, 138, 112], [121, 122, 125]]
        )
        dust = rng.choice(
            [[162, 131, 104], [149, 130, 118], [123, 114, 101], [160, 143, 125]]
        )
        return cls(
            rng.uniform(-np.pi, np.pi, 6),
            stone,
            dust,
            sun / np.linalg.norm(sun),
            rng.uniform(0.73, 1.3),
            rng.uniform(0.18, 0.58),
        )

    def render(self, rig, noise, *, small=False):
        """Trace all rays, including the chassis, with no next-frame warping."""
        left, _, rotation = sensor.optics(rig, noise)
        ray = directions(16 if small else 4) @ rotation.T
        dist, length = sensor._cast(rig.model, rig.data, left, ray)
        valid = dist > 0
        point = left + ray * (np.maximum(dist, 0) / length)[..., None]
        x, y, z = np.moveaxis(point, -1, 0)
        # World-space albedo with large strata, fine grain and a sparse dark tail.
        a, b, c, d, e, f = self.phase
        band = np.sin(4.3 * x + 1.6 * y + a + 0.7 * np.sin(7.2 * y + b))
        grain = np.sin(56 * x + 23 * y + 11 * z + c) * np.sin(
            41 * y - 29 * x + d
        ) + 0.52 * np.sin(138 * x + 157 * y + 39 * z + e) * np.cos(181 * y + f)
        gravel = (grain < -0.91) * 0.5
        shade = 1 + self.contrast * (0.32 * band + 0.44 * grain - gravel)
        # Box faces use the directional diffuse component. The ground is flat.
        normal = np.zeros_like(point)
        normal[..., 2] = 1
        for box in rig.scene.patches:
            for axis, center, size in (
                (0, box.x, box.half_length),
                (1, box.y, box.half_width),
            ):
                offset = point[..., axis] - center
                wall = (
                    (np.abs(np.abs(offset) - size) < 1e-6)
                    & (z > 0.0)
                    & (z < box.height)
                )
                normal[wall] = 0
                normal[..., axis][wall] = np.sign(offset[wall])
        light = 0.62 + 0.57 * np.maximum(0, normal @ self.sun)
        surface = np.where((z > 1e-5)[..., None], self.stone, self.dust)
        rgb = (shade * light)[..., None] * surface
        haze = np.clip(dist / 26, 0, 0.5)[..., None]
        sky = np.array([204.0, 210.0, 222.0]) - np.clip(ray[..., 2:], 0, 1) * np.array(
            [124.0, 83.0, 38.0]
        )
        color = np.where(valid[..., None], rgb * (1 - haze) + sky * haze, sky)
        return np.rint(np.clip(self.gain * color, 0, 255)).astype("u1")
