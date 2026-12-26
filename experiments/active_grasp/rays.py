"""Sensor-only prediction of local convex depth kernels on measured rays.

Each exposure supplies at most one range per original pixel. The estimate is
a disparity residual in metres, scaled so a positive residual represents a
surface above the calibrated table. The same scale is used in both views.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import cv2 as cv
import numpy as np

from grip_depth.proposal import U, V
from rover_replay.records import canonical, digest, parse

SHAPE = U.shape
KERNELS = ("point", "local", "wide", "color", "joint")
SIZES = (16, 20, len(KERNELS))


@dataclass(frozen=True)
class Rays:
    values: np.ndarray
    count: np.ndarray
    scatter: np.ndarray
    origin: float
    floor: np.ndarray
    frames: int

    def height(self, residual):
        return residual / (1.0 + residual / self.origin)

    def depth(self, residual):
        return self.floor / (1.0 + residual / self.origin)

    @property
    def valid(self):
        return self.count >= max(2, (self.frames + 1) // 2)


def project(focal, rig):
    """Pinhole rays to a surveyed level support plane."""
    r, t = rig.rotation, rig.translation
    if (
        r.shape != (3, 3)
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-7, rtol=0)
        or not np.linalg.det(r) > 0.99999
        or t.shape != (3,)
        or not np.isfinite(t).all()
        or not 100 <= focal <= 300
    ):
        raise ValueError("camera calibration")
    cosine = -((U * r[0, 2] + V * r[1, 2]) / focal + r[2, 2])
    origin = float(-t @ r[:, 2])
    if not 0.20 < origin < 1.35 or cosine.min() < 0.25:
        raise ValueError("unsupported table orientation")
    return origin, (origin / cosine).astype(np.float32)


def observe(depth, focal, rig):
    if (
        depth.ndim != 3
        or not 4 <= len(depth) <= 9
        or depth.shape[1:] != SHAPE
        or depth.dtype != np.float32
        or np.isinf(depth).any()
        or (depth <= 0).any()
    ):
        raise ValueError("unsupported axial depth")
    origin, floor = project(focal, rig)
    valid = (depth > 0.2) & (depth < 2.0)
    residual = (floor / np.where(valid, depth, floor) - 1.0) * origin
    valid &= (residual > -0.08) & (residual < 0.22)
    count = valid.sum(0, dtype=np.float32)
    samples = np.where(valid, residual, 0.0)
    mean = samples.sum(0) / np.maximum(1.0, count)
    scatter = np.sqrt(
        np.maximum(0, (samples * samples).sum(0) - count * mean * mean)
        / np.maximum(1.0, count - 1.0)
    )
    return Rays(mean, count, scatter, origin, floor, len(depth))


@dataclass(frozen=True)
class Features:
    rays: Rays
    kernels: np.ndarray
    signals: np.ndarray

    def estimate(self, method, model=None):
        if method == "learned":
            if model is None:
                raise ValueError("missing kernel predictor")
            w = model.weights(self.signals)
            values = (self.kernels * w).sum(-1)
        else:
            values = self.kernels[..., KERNELS.index(method)]
        # No spatial estimate can make an unmeasured ray eligible.
        return np.where(self.rays.valid, values, np.nan).astype(np.float32)


def features(rays, rgb):
    """Compute five convex estimates and local guide statistics in SI units."""
    if (
        rgb.shape != (rays.frames, *SHAPE, 3)
        or rgb.dtype != np.uint8
        or rays.values.shape != SHAPE
    ):
        raise ValueError("incompatible guide")
    guide = rgb.mean(axis=0, dtype=np.float32)
    weight = rays.valid.astype(np.float32)
    h = np.where(rays.valid, rays.values, 0.0)

    def stats(radius):
        def box(value):
            return cv.boxFilter(
                value,
                -1,
                (radius, radius),
                normalize=False,
                borderType=cv.BORDER_CONSTANT,
            )

        n = box(weight)
        mean = box(h) / np.maximum(n, 1.0)
        spread = np.sqrt(np.maximum(box(h * h) / np.maximum(n, 1.0) - mean**2, 0))
        return mean, spread, n / (radius * radius)

    local, std3, n3 = stats(3)
    wide, std7, n7 = stats(7)
    color = h.copy()
    joint = h.copy()
    norm_color = weight.copy()
    norm_joint = weight.copy()
    # Opposite directions use the same guide and gaps. Add each edge once.
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        first = np.s_[: SHAPE[0] - dy, max(0, -dx) : SHAPE[1] - max(0, dx)]
        other = np.s_[dy:, max(0, dx) : SHAPE[1] - max(0, -dx)]
        delta = guide[first] - guide[other]
        chroma = np.einsum("ijk,ijk->ij", delta, delta)
        dc = weight[first] * weight[other] / (1.0 + chroma / (12.0**2))
        joint_weight = dc / (1.0 + ((h[first] - h[other]) / 0.014) ** 2)
        for total, mass, coeff in (
            (color, norm_color, dc),
            (joint, norm_joint, joint_weight),
        ):
            total[first] += coeff * h[other]
            total[other] += coeff * h[first]
            mass[first] += coeff
            mass[other] += coeff
    color /= np.maximum(norm_color, 1.0)
    joint /= np.maximum(norm_joint, 1.0)
    kernels = np.stack((h, local, wide, color, joint), axis=-1)
    signals = np.stack(
        (
            h / 0.030,
            local / 0.030,
            wide / 0.030,
            (local - h) / 0.010,
            (wide - h) / 0.010,
            (color - h) / 0.010,
            (joint - h) / 0.010,
            std3 / 0.010,
            std7 / 0.010,
            norm_color / 9.0,
            norm_joint / 9.0,
            rays.count / 9.0,
            rays.count / rays.frames,
            rays.scatter / 0.010,
            n3,
            n7,
        ),
        axis=-1,
    )
    return Features(rays, kernels, signals)


@dataclass(frozen=True)
class Model:
    first: np.ndarray
    bias: np.ndarray
    second: np.ndarray
    offset: np.ndarray

    def __post_init__(self):
        c, h, k = SIZES
        for a, shape in zip(self.params, ((h, c), (h,), (k, h), (k,)), strict=True):
            if (
                a.shape != shape
                or a.dtype != np.float32
                or not np.isfinite(a).all()
                or abs(a).max() > 100
            ):
                raise ValueError("invalid kernel parameters")

    @property
    def params(self):
        return self.first, self.bias, self.second, self.offset

    def weights(self, x):
        hidden = np.maximum(x @ self.first.T + self.bias, 0.0)
        y = hidden @ self.second.T + self.offset
        w = np.exp(y - np.max(y, axis=-1, keepdims=True))
        return w / w.sum(-1, keepdims=True)

    @property
    def key(self):
        return digest(canonical([v.tolist() for v in self.params]))

    @classmethod
    def load(cls, path):
        raw = path.read_bytes()
        doc = parse(raw)
        if (
            doc["format"] != "grasp-kernels-v1"
            or doc["input"] != digest(Path(__file__).read_bytes())
            or canonical(doc) + b"\n" != raw
            or doc["kernels"] != list(KERNELS)
            or doc["sizes"] != list(SIZES)
        ):
            raise ValueError("different ray model")
        model = cls(*(np.asarray(v, np.float32) for v in doc["weights"]))
        if model.key != doc["key"]:
            raise ValueError("different kernel weights")
        return model
