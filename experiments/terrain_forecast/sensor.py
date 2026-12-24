"""Simulated passive stereo disparity from the articulated fixture.

Occlusion is evaluated against the actual world and chassis on both sides.
Only disparity crosses this module's observation boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from rover_replay.ground import Mount
from rover_replay.records import finite

# Reuse the forward mount's placeholder rectified intrinsics. Simulate one
# sample at each second source pixel without changing the disparity units.
RIG = Mount()
STRIDE = 2
SHAPE = (RIG.camera.height // STRIDE, RIG.camera.width // STRIDE)
BASELINE = 0.12
MULTIPLIER = 16
SCALE = RIG.camera.fx * BASELINE * MULTIPLIER
OFFSET = np.array([RIG.pose.x, RIG.pose.y, 0.344])


@dataclass(frozen=True)
class Noise:
    sigma_px: float = 0.16
    missing: float = 0.08
    speckle: float = 0.002
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    horizontal_m: float = 0.0
    vertical_m: float = 0.0
    disparity_bias: float = 0.0

    def __post_init__(self):
        if (
            not finite(*vars(self).values())
            or not 0 <= self.sigma_px <= 3
            or min(self.missing, self.speckle) < 0
            or self.missing + self.speckle > 1
            or max(abs(self.pitch), abs(self.yaw), abs(self.roll)) > 0.25
            or max(abs(self.horizontal_m), abs(self.vertical_m)) > 0.15
            or abs(self.disparity_bias) > 2
        ):
            raise ValueError("disparity fixture parameters")


@lru_cache(maxsize=1)
def rays():
    k = RIG.camera
    v, u = np.mgrid[1 : k.height : STRIDE, 1 : k.width : STRIDE]
    xyz = np.stack(((u - k.cx) / k.fx, (v - k.cy) / k.fy, np.ones_like(u)), axis=-1)
    xyz.flags.writeable = False
    return xyz


def _cast(model, data, origin, directions):
    import mujoco as mj

    lengths = np.linalg.norm(directions, axis=-1)
    unit = np.ascontiguousarray(directions / lengths[..., None], dtype=float)
    n = lengths.size
    geom = np.empty(n, dtype=np.int32)
    distances = np.empty(n, dtype=float)
    mj.mj_multiRay(
        model, data, origin, unit.ravel(), None, 1, -1, geom, distances, n, 10.0
    )
    return distances.reshape(lengths.shape), lengths


def _rotation(n):
    # Fixed mounting errors perturb the sensor, never its reconstruction.
    sy, sp, sr = np.sin([n.yaw, n.pitch, n.roll])
    cy, cp, cr = np.cos([n.yaw, n.pitch, n.roll])
    return (
        np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        @ RIG.rotation()
    )


def optics(rig, noise):
    body = rig.data.body("base_link")
    R = body.xmat.reshape(3, 3)
    left = body.xpos + R @ (OFFSET + [noise.horizontal_m, 0.0, noise.vertical_m])
    rotation = R @ _rotation(noise)
    right = left + BASELINE * rotation[:, 0]
    return left, right, rotation


def ideal(rig, noise=Noise()):
    """Render axial depth, suppressing points hidden in the other camera."""
    left, right, rotation = optics(rig, noise)
    d = np.einsum("uvj,ij->uvi", rays(), rotation)
    distance, length = _cast(rig.model, rig.data, left, d)
    depth = distance / length
    valid = (depth >= 0.24) & (depth <= 5.5)
    # Right rays to the exact same surface point. An earlier intersection
    # represents a binocular occlusion. Right projection must also be in view.
    to_right = d * np.where(valid, depth, 1.0)[..., None] + (left - right)
    second, required = _cast(rig.model, rig.data, right, to_right)
    u = np.arange(1, RIG.camera.width, STRIDE)
    inside = u >= RIG.camera.fx * BASELINE / np.where(valid, depth, 1.0)
    paired = valid & inside & (np.abs(second - required) < 0.004)
    return np.where(paired, depth, np.nan)


def disparity(depth, rng, noise):
    if depth.shape != SHAPE or np.isinf(depth).any() or np.any(depth <= 0):
        raise ValueError("axial depth")
    ok = np.isfinite(depth)
    d = (SCALE / MULTIPLIER) / np.where(ok, depth, 1.0)
    d += rng.normal(noise.disparity_bias, noise.sigma_px, SHAPE)
    quality = rng.random(SHAPE)
    bad = quality > 1.0 - noise.speckle
    d = np.where(bad, d * rng.uniform(0.65, 1.7, SHAPE), d)
    units = np.rint(d * MULTIPLIER)
    accept = ok & (quality >= noise.missing) & (units > 0) & (units <= 65535)
    return np.where(accept, units, 0).astype("<u2")


def capture(rig, seed, noise=Noise()):
    return disparity(ideal(rig, noise), np.random.default_rng(seed), noise)


def depth_m(units):
    if units.shape != SHAPE or units.dtype != np.dtype("uint16"):
        raise ValueError("disparity input")
    return np.divide(SCALE, units, out=np.full(SHAPE, np.nan), where=units > 0)
