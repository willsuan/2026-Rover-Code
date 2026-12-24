"""Stationary, calibrated stereo bursts to per-ray evidence in a table frame.

The depth samples are axial metres at the original pixels. Multiple exposures
can improve the precision of one ray. They do not create independent rays.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import cv2 as cv
from grip_depth.proposal import D
from low_obstacles import geometry as G

LAYOUT = (2, G.CHANNELS, G.HEIGHT, G.WIDTH)
# Include the entire area around both jaw corridors. Exclude only the modeled
# center of the handle from the extra detection and calibration region.
REGION = np.abs(G.Y) >= 0.021


def inputs(pair, rgb, z):
    if tuple(v.index for v in pair) != (0, 1):
        raise ValueError("view order")
    if (
        z.ndim != 4
        or z.shape[0] != 2
        or z.shape[1] not in (5, 9)
        or z.shape[2:] != (160, 160)
        or z.dtype != np.float32
        or rgb.dtype != np.uint8
        or rgb.shape != (*z.shape, 3)
        or np.isinf(z).any()
        or (z <= 0).any()
    ):
        raise ValueError("invalid exposure arrays")
    for i, v in enumerate(pair):
        r, t = v.rig.rotation, v.rig.translation
        if (
            r.shape != (3, 3)
            or t.shape != (3,)
            or not np.isfinite([*r.flat, *t]).all()
            or not np.allclose(r.T @ r, np.eye(3), atol=1.0e-6, rtol=0)
            or abs(np.linalg.det(r) - 1.0) > 1.0e-6
            or not 100.0 <= v.image.focal <= 300.0
            or not np.array_equal(v.image.rgb, rgb[i, -1])
        ):
            raise ValueError("unmatched camera")


@dataclass(frozen=True)
class Rays:
    dx: np.ndarray
    dy: np.ndarray
    cosine: np.ndarray
    origin: np.ndarray
    floor_distance: np.ndarray
    region: np.ndarray
    reference: np.ndarray


def rays(view, basis):
    direction = (
        D * [1.0 / view.image.focal, 1.0 / view.image.focal, 1.0]
    ) @ view.rig.rotation
    x, y, h = np.moveaxis(direction, -1, 0)
    origin = -view.rig.translation @ view.rig.rotation
    if not 0.2 < origin[2] < 1.35 or h.max() >= -0.25:
        raise ValueError("outside table geometry")
    distance = -origin[2] / h
    a, b = basis.coordinates(
        0.5 + origin[0] + x * distance, 0.083 + origin[1] + y * distance
    )
    # A broad guard band keeps slanted rays hitting elevated surfaces. The
    # remaining sparse set is for plane fitting, never for occupancy.
    roi = (abs(a) < 0.14) & (abs(b) < 0.115)
    background = (abs(b) > 0.1) & (distance > 0.2) & (distance < 2.0)
    stride = np.zeros_like(roi)
    stride[::2, ::2] = True
    reference = background & stride
    if np.count_nonzero(roi) < 256 or np.count_nonzero(reference) < 256:
        raise ValueError("insufficient field")
    return Rays(x[roi], y[roi], -h, origin, distance, roi, reference)


def background(r, z):
    """Estimate robust offset and spread independently for each exposure."""
    ref = r.reference
    error = (r.floor_distance[ref] - z[:, ref]) * r.cosine[ref]
    core = np.isfinite(error) & (np.abs(error) < 0.030)
    if (core.sum(1) < np.maximum(128, 0.30 * error.shape[1])).any():
        raise ValueError("background missing")
    # Medians per exposed image are independent of the count and depth of
    # missing foreground pixels. Reject large disagreement with calibration.
    offsets = []
    noise = []
    for row, valid in zip(error, core, strict=True):
        sample = row[valid]
        offset = float(np.median(sample))
        sigma = float(1.4826 * np.median(abs(sample - offset)))
        if abs(offset) > 0.006 or sigma > 0.015:
            raise ValueError("plane changed")
        offsets.append(offset)
        noise.append(max(0.002, sigma))
    return np.array(offsets)[:, None], np.array(noise)[:, None]


def temporal(r, z):
    offset, sigma = background(r, z)
    roi = r.region
    data = z[:, roi]
    ok = (data > 0.2) & (data < 2.0)
    n = ok.sum(0)
    h = (r.floor_distance[roi] - np.where(ok, data, 0.0)) * r.cosine[roi] - offset
    # Measurements inconsistent with the support slab do not contribute.
    ok &= (h > -0.04) & (h < 0.12)
    sup = ok.sum(0)
    keep = (sup >= 2) & (2 * sup >= n)
    if keep.sum() < 200:
        raise ValueError("insufficient stationary rays")
    weights = ok[:, keep] / (sigma * sigma)
    mass = weights.sum(0)
    mean = (weights * h[:, keep]).sum(0) / mass
    residual = np.square(h[:, keep] - mean) * weights
    inflation = np.sqrt(np.maximum(1.0, residual.sum(0) / (sup[keep] - 1)))
    # Limit the leverage of any ray, and attenuate inconsistent returns.
    stat = np.clip(mean * np.sqrt(mass) / inflation, -4.0, 7.0)
    return keep, mean, stat, sup[keep] / len(z), inflation


def contrast(images, roi):
    """Local contrast only. No texture from an unobserved ray is inserted."""
    avg = images.astype(np.float32, copy=False).mean(axis=0)
    local = avg - cv.GaussianBlur(avg, (9, 9), 1.8)
    v = local[roi]
    luminance = np.abs(v.mean(1))
    chroma = v.max(1) - v.min(1)
    return np.minimum(luminance / 40.0, 1.0), np.minimum(chroma / 32.0, 2.0)


def raster(view, basis, rgb, z):
    r = rays(view, basis)
    keep, h, stat, support, scatter = temporal(r, z)
    y0, y1 = contrast(rgb, r.region)
    # Use the estimated height on the original ray to project it once.
    distance = (r.origin[2] - h) / r.cosine[r.region][keep]
    x = r.origin[0] + r.dx[keep] * distance + 0.5
    y = r.origin[1] + r.dy[keep] * distance + 0.083
    a, b = basis.coordinates(x, y)
    col = np.floor(a / G.PITCH + G.WIDTH / 2).astype(int)
    row = np.floor(b / G.PITCH + G.HEIGHT / 2).astype(int)
    used = (col >= 0) & (col < G.WIDTH) & (row >= 0) & (row < G.HEIGHT)
    ids = col[used] + G.WIDTH * row[used]
    weight = np.bincount(ids, minlength=G.WIDTH * G.HEIGHT)
    mass = np.maximum(1, weight)
    if np.count_nonzero(weight) < 0.25 * len(weight):
        raise ValueError("insufficient cell support")

    def total(values):
        return np.bincount(ids, weights=values[used], minlength=len(weight))

    def peak(values):
        x = np.zeros(len(weight))
        np.maximum.at(x, ids, values[used])
        return x

    values = np.stack(
        (
            weight,
            total(stat) / mass / 2.0,
            peak(stat) / 2.0,
            total(np.clip(h * 100.0, -2.0, 4.0)) / mass,
            total(support) / mass,
            total(1.0 / scatter) / mass,
            peak(y0[keep]),
            peak(y1[keep]),
        )
    )
    # Store and consume identical features in training and offline replay.
    return values.reshape(G.CHANNELS, G.HEIGHT, G.WIDTH).astype("<f2")


def measure(pair, rgb, z):
    inputs(pair, rgb, z)
    basis = G.reference(pair)
    return basis, np.stack([raster(v, basis, rgb[i], z[i]) for i, v in enumerate(pair)])


def statistic(features):
    """Most supported local excess among compact kernels, in ranking units."""
    a = features.astype(np.float32)
    if (
        a.shape != LAYOUT
        or not np.isfinite(a).all()
        or (a[:, 0] < 0).any()
        or (np.abs(a) > 512).any()
    ):
        raise ValueError("bad temporal raster")
    count = a[:, 0]
    votes = count.sum(0) * REGION
    total = 2 * (count * a[:, 1]).sum(0) * REGION
    out = np.zeros_like(votes)
    for w in (3, 5):

        def window(x):
            return cv.boxFilter(
                x, -1, (w, w), normalize=False, borderType=cv.BORDER_CONSTANT
            )

        n = window(votes)
        score = window(total) / np.sqrt(np.maximum(n, 1.0))
        out = np.maximum(out, np.where(n >= 6, score, 0.0))
    return out * REGION
