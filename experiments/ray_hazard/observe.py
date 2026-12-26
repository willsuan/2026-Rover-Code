"""Ray-level observations and calibrated cross-view hypotheses.

Only rays with direct range support can receive an estimate. The other
camera contributes measurements at three possible surface heights.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from active_grasp import rays
from grip_depth.proposal import D
from near_surface.measure import inputs

PLANES = (0.0, 0.007, 0.032)  # support, low obstacle, nominal upper handle
METHODS = ("point", "temporal", "color", "joint", "learned")
MODELS = ("uniform", "single", "range", "clean", "paired")
DEPTH = 10
CHANNELS = 20
WIDTH = (len(PLANES) + 1) * CHANNELS
SCALE = 8.0  # all targets are millimetres


def columns(method):
    if method not in MODELS:
        raise ValueError("unknown evidence model")
    selected = np.arange(WIDTH).reshape(-1, CHANNELS)
    if method == "single":
        selected = selected[:1]
    elif method == "range":
        selected = selected[:, :DEPTH]
    return selected.ravel()


def correspondence(view, peer, height):
    """Flattened peer indices. Reserve the last row for unsupported projections."""
    if height not in PLANES:
        raise ValueError("unknown surface hypothesis")
    origin = -view.rig.translation @ view.rig.rotation
    direction = (
        D * [1 / view.image.focal, 1 / view.image.focal, 1.0]
    ) @ view.rig.rotation
    point = origin + direction * ((height - origin[2]) / direction[..., 2:])
    camera = point @ peer.rig.rotation.T + peer.rig.translation
    if camera[..., 2].min() < 0.2 or not np.isfinite(camera).all():
        raise ValueError("peer projection")
    i, j = np.moveaxis(
        np.rint(79.5 + peer.image.focal * camera[..., :2] / camera[..., 2:]).astype(
            int
        ),
        -1,
        0,
    )
    keep = (i >= 0) & (j >= 0) & (i < 160) & (j < 160)
    return np.where(keep, j * 160 + i, 160**2).ravel()


def color_features(rgb, support):
    """Contrast on the observed plate, retaining its sign across the cameras."""
    average = rgb.mean(0, dtype=np.float32)
    if support.sum() < 500:
        raise ValueError("insufficient surface")
    chroma = average - average.mean(-1, keepdims=True)
    center = np.median(chroma[support], axis=0)
    variation = np.median(abs(chroma[support] - center), axis=0) * 1.4826
    relative = (chroma - center) / np.maximum(variation, 3.0)
    low = cv.GaussianBlur(average, (9, 9), 1.8)
    difference = average - low
    return (
        relative[..., 0] / 3.0,
        relative[..., 1] / 3.0,
        relative[..., 2] / 3.0,
        np.linalg.norm(relative, axis=-1) / 3.0,
        difference.mean(-1) / 20.0,
        np.linalg.norm(difference, axis=-1) / 30.0,
    )


@dataclass(frozen=True)
class Camera:
    q: rays.Rays
    keep: np.ndarray
    mm: dict
    values: np.ndarray
    projection: tuple


def camera(view, peer, rgb, depth, kernel):
    q = rays.observe(depth, view.image.focal, view.rig)
    f = rays.features(q, rgb)
    keep = q.valid & np.isfinite(view.image.depth)
    if keep.sum() < 1200:
        raise ValueError("unobserved camera")
    x = f.signals
    h = q.height(q.values)
    estimates = {
        k: q.height(f.estimate(k, kernel)) * 1000
        for k in ("point", "color", "joint", "learned")
    }
    estimates["temporal"] = q.origin * (1 - view.image.depth / q.floor) * 1000
    channels = (
        np.ones_like(h),
        h * (1000 / SCALE),
        q.height(f.kernels[..., 1]) * (1000 / SCALE),
        q.height(f.kernels[..., 2]) * (1000 / SCALE),
        x[..., 7],
        x[..., 8],
        q.count / 9,
        q.scatter / 0.010,
        x[..., 14],
        x[..., 15],
        estimates["joint"] / SCALE,
        estimates["color"] / SCALE,
        x[..., 9],
        x[..., 10],
        *color_features(rgb, keep & (abs(h) < 0.012)),
    )
    fields = np.stack(channels, axis=-1)
    values = np.where(keep[..., None], fields, 0.0).clip(-10.0, 10.0).astype(np.float32)
    if values.shape != (*rays.SHAPE, CHANNELS) or not np.isfinite(values).all():
        raise ValueError("bad ray features")
    padded = np.zeros((160**2 + 1, CHANNELS), np.float32)
    padded[:-1] = values.reshape(-1, CHANNELS)
    return Camera(
        q, keep, estimates, padded, tuple(correspondence(view, peer, t) for t in PLANES)
    )


@dataclass(frozen=True)
class Pair:
    eyes: tuple[Camera, Camera]

    def features(self, eye, flat):
        if eye not in (0, 1) or flat.ndim != 1:
            raise ValueError("invalid source")
        obs, peer = self.eyes[eye], self.eyes[1 - eye]
        if (
            (flat < 0).any()
            or (flat >= 160**2).any()
            or not obs.keep.ravel()[flat].all()
        ):
            raise ValueError("unmeasured ray")
        return np.concatenate(
            [obs.values[flat], *(peer.values[index[flat]] for index in obs.projection)],
            axis=1,
        )


def extract(pair, rgb, depth, kernel):
    inputs(pair, rgb, depth)
    return Pair(
        tuple(
            camera(v, pair[1 - i], rgb[i], depth[i], kernel) for i, v in enumerate(pair)
        )
    )
