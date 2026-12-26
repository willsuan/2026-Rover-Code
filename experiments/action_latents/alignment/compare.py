"""One calibrated RGB crop and one simulated depth surface at a time."""

from __future__ import annotations
import numpy as np
from .surface import START, SHAPE, reduce_blocks


def pixels(rgb):
    if (
        rgb.ndim != 4
        or rgb.shape[1:] != (60, 96, 3)
        or rgb.dtype != np.uint8
        or not len(rgb)
    ):
        raise ValueError("expected original RGB observations")
    cut = rgb[:, START : START + SHAPE[0]].astype("<f4")
    visible = (cut.max(axis=-1) > 1).mean(axis=(1, 2)) > 0.95
    x = cut - cut.mean((1, 2), keepdims=True)
    light = x.mean(3, keepdims=True)
    contrast = np.sqrt(light.var((1, 2, 3), keepdims=True) + 2.5**2)
    z = np.concatenate((light / contrast, (x - light) / 5.0), axis=3)
    return np.clip(z, -5.0, 5.0).transpose(0, 3, 1, 2).copy(), visible & (
        contrast[:, 0, 0, 0] > 3
    )


def saliency(x):
    """Conventional baseline. Luminance edges plus global color deviations."""
    p = x[:, 0]
    y, u = np.gradient(p, axis=(1, 2))
    edge = np.sqrt(y * y + u * u)
    chroma = np.abs(x[:, 1:]).mean(1)
    return reduce_blocks(np.clip(0.25 * edge + 0.40 * chroma, 0.0, 1.0))


def disagreement(v, depth, weight):
    if v.shape != depth.shape or depth.shape != weight.shape or v.shape[1:] != (16, 48):
        raise ValueError("different camera grids")
    for arr in (v, depth, weight):
        if not np.isfinite(arr).all() or not 0 <= arr.min() <= arr.max() <= 1.000001:
            raise ValueError("invalid evidence map")
    mass = (weight * (v * v + depth * depth)).sum((1, 2))
    return (weight * np.square(v - depth)).sum((1, 2)) / (mass + 3.0)


def evidence(prediction, depth, weight):
    """Summary of shared support, contradiction and the amount of structure."""
    relative = disagreement(prediction, depth, weight)

    def mass(x):
        return x.sum((1, 2), dtype=np.float64)

    p, d, w = prediction, depth, weight
    px, dx = mass(p * p * w), mass(d * d * w)
    shared = mass(p * d * w)

    def clipped(x):
        return np.log(np.maximum(x, 1e-6))

    features = [
        relative,
        mass(w) / 768,
        clipped(0.05 + px),
        clipped(0.05 + dx),
        clipped(0.05 + shared),
        clipped(0.05 + mass(w * (p - d) ** 2)),
        shared / (0.05 + px),
        shared / (0.05 + dx),
        shared / np.sqrt((0.005 + px) * (0.005 + dx)),
    ]
    for a, b in ((p, d), (d, p)):
        difference = np.maximum(0, a - b)
        features.extend(
            [
                np.max(w * a, (1, 2)),
                np.max(w * difference, (1, 2)),
                np.max(w * a * a * b, (1, 2)),
                clipped(0.05 + mass(w * a)),
                clipped(0.05 + mass(w * difference * difference)),
                mass(w * a * a * (1 - b)) / (0.05 + mass(w * a * a)),
            ]
        )
    return np.column_stack(features).astype("<f4")
