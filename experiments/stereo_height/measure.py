"""Lift one rectified pair into the measured grid. No renderer dependency."""

from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np

from hazard_map import features
from single_survey import project
from stereo_quality import matcher
from stereo_quality.data import Images, Stereo
from terrain_forecast import sensor as S

K = S.RIG.camera
CAM = Stereo(
    S.SHAPE[1],
    S.SHAPE[0],
    K.fx / S.STRIDE,
    (K.cx - 1) / S.STRIDE,
    (K.cy - 1) / S.STRIDE,
    0.0,
    S.BASELINE,
    32,
)
ARMS = ("depth", "reduced", "agreement")
KEEP = (0, 1, 2, 6, 7, 8, 9, 10, 14, 15)
SPARE = tuple(j for j in range(len(project.CHANNELS)) if j not in KEEP)
COSTS = ("agree_000", "agree_041", "agree_082", "agree_123", "agree_164", "texture")
HEIGHTS = np.arange(5) * project.LAYERS[0]
# A small cross and diagonal pattern avoids a dense H x W x D x K plane sweep.
OFFSETS = np.array(
    [(i, j) for i in range(-2, 3) for j in range(-2, 3) if abs(i) + abs(j) <= 2], "f4"
)


def disparity(pair):
    if (
        type(pair) is not np.ndarray
        or pair.dtype != np.uint8
        or pair.shape != (2, *S.SHAPE)
    ):
        raise ValueError("two rectified grayscale images required")
    z = matcher.match(Images(CAM, *pair), algorithm="three")
    valid = z.valid & (z.error <= 1.0)
    return np.where(valid, np.rint(z.disparity * (S.STRIDE * S.MULTIPLIER)), 0).astype(
        "u2"
    )


def project_heights(plane):
    # Recover homogeneous rectified pixels at two heights. The camera-frame
    # coordinates are affine in height even on an inclined fitted plane.
    u, v, d = project.pixels(plane)
    z = S.SCALE / d
    q = np.stack((u * z, v * z, z), axis=0)
    alpha = ((HEIGHTS - project.LAYERS[0]) / (project.LAYERS[1] - project.LAYERS[0]))[
        None, :, None, None
    ]
    x, y, z = q[:, 0:1] + alpha * (q[:, 1:2] - q[:, 0:1])
    if np.any(z <= 0.1) or not np.isfinite(z).all():
        raise ValueError("invalid hypothesized camera depth")
    return (
        (x / z).astype("f4"),
        (y / z).astype("f4"),
        (CAM.f_px * CAM.baseline_m / z).astype("f4"),
    )


def appearance(pair, plane):
    u, v, d = project_heights(plane)
    inside = (u - d >= 2) & (u <= CAM.width - 3) & (v >= 2) & (v <= CAM.height - 3)
    x = u[..., None] + OFFSETS[:, 0]
    y = (v[..., None] + OFFSETS[:, 1]).reshape(-1, len(OFFSETS))

    def sample(src, xx):
        vals = cv2.remap(src.astype("f4"), xx.reshape(y.shape), y, cv2.INTER_LINEAR)
        vals -= vals.mean(1, keepdims=True)
        return vals

    left = sample(pair[0], x)
    right = sample(pair[1], x - d[..., None])

    def dot(a, b):
        return np.einsum("ij,ij->i", a, b).reshape(inside.shape) / len(OFFSETS)

    a = dot(left, left)
    b = dot(right, right)
    # Regularize low contrast. Avoid turning a flat pair into strong agreement.
    match = dot(left, right) / np.sqrt((a + 16.0) * (b + 16.0))
    texture = np.sqrt(np.maximum(0.0, np.minimum(a, b))) / 32.0
    return np.concatenate(
        [
            np.where(inside, match, 0.0).clip(-1.0, 1.0),
            np.where(inside, texture, 0.0).max(0, keepdims=True).clip(0.0, 1.0),
        ]
    )


@dataclass(frozen=True)
class Frame:
    patch: features.Patch
    agreement: np.ndarray


def read(pair):
    p = project.patch(disparity(pair))
    if p.preview.plane is None:
        return Frame(p, np.zeros((len(COSTS), *features.PLAN), "f4"))
    return Frame(p, appearance(pair, p.preview.plane))


def inputs(layers, agreement, arm):
    if (
        arm not in ARMS
        or layers.shape[-3:] != features.SHAPE
        or agreement.shape != (*layers.shape[:-3], len(COSTS), *features.PLAN)
        or layers.dtype not in (np.float32, np.float16)
        or layers.dtype != agreement.dtype
    ):
        raise ValueError("stereo height features")
    if arm == "depth":
        return layers
    x = layers.copy()
    x[..., SPARE, :, :] = agreement if arm == "agreement" else 0.0
    return x


def channels(arm):
    if arm not in ARMS:
        raise ValueError("stereo height mode")
    columns = list(project.CHANNELS)
    if arm != "depth":
        for name, i in zip(COSTS, SPARE, strict=True):
            columns[i] = name if arm == "agreement" else "zero_" + str(i)
    return columns
