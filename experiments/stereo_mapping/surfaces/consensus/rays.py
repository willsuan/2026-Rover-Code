"""Compare independent frame intersections along one set of projected rays."""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from ... import quarry
from .. import scan
from . import CANDIDATES, CONTEXT


@dataclass(frozen=True)
class Evidence:
    indices: np.ndarray
    values: np.ndarray
    weights: np.ndarray
    samples: np.ndarray


def intersections(maps, coarse, camera_from_map, camera=quarry.CAMERA):
    """Render disks separately by frame. The prior map fixes all eligible locations."""
    threshold = camera.baseline_m * camera.f_px / 3.0
    indices = np.flatnonzero(coarse.disparity >= threshold)
    shape = (len(indices), len(maps.sources))
    depths = np.zeros(shape, np.float32)
    weights = np.zeros_like(depths)
    samples = np.full(shape, -1, np.int32)
    x, y = indices % camera.width, indices // camera.width
    rays = np.column_stack(
        (
            (x - camera.cx_px) / camera.f_px,
            (y - camera.cy_px) / camera.f_px,
            np.ones(len(x)),
        )
    ).astype(np.float32)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    rays = rays @ camera_from_map[:3, :3].astype(np.float32)
    for j, source in enumerate(maps.sources):
        if not len(source):
            continue
        disks = source.copy()
        disks[:, 5] *= 1.8
        fine = scan.Surface(disks, np.empty((len(disks), 0), np.float32), None)
        mapped = scan.render(fine, camera_from_map, camera)
        winner = mapped.winner.ravel()[indices]
        i = np.flatnonzero(winner >= 0)
        if not len(i):
            continue
        selected = winner[i]
        centre = source[selected]
        d = mapped.disparity.ravel()[indices[i]]
        # Original radius is the width of one pixel footprint in metres.
        source_d = camera.baseline_m / centre[:, 5]
        incidence = np.clip(-np.sum(centre[:, 8:11] * rays[i], axis=1), 0, 1)
        sigma = 0.18 * np.square(d / source_d)
        weight = centre[:, 4] * np.minimum(incidence * 2, 1) ** 2 / (0.45**2 + sigma**2)
        depths[i, j] = d
        weights[i, j] = weight
        samples[i, j] = selected
    return Evidence(indices, depths, weights, samples)


@dataclass(frozen=True)
class Proposals:
    indices: np.ndarray
    data: np.ndarray


def sample(values, column):
    return values[np.arange(len(values)), column]


def weighted_median(values, weights, order, fallback):
    """Choose an observed source. If no frame votes, keep the existing estimate."""
    partial = np.cumsum(np.take_along_axis(weights, order, axis=1), axis=1)
    crossing = np.argmax(partial >= partial[:, -1:] * 0.5, axis=1)
    median = sample(values, sample(order, crossing))
    return np.where(partial[:, -1] > 0, median, fallback)


def foreground(sorted_values, count):
    """Find the nearest disparity band with at least three views and 10% agreement."""
    votes = np.maximum(3, (count + 9) // 10)
    lower = np.arange(sorted_values.shape[1])[None, :] - votes[:, None] + 1
    edge = np.take_along_axis(sorted_values, np.maximum(lower, 0), axis=1)
    good = (
        (sorted_values - edge <= np.maximum(1.2, sorted_values * 0.026))
        & (edge > 0)
        & (lower >= 0)
    )
    end = sorted_values.shape[1] - 1 - np.argmax(good[:, ::-1], axis=1)
    mode = (sample(sorted_values, end) + sample(edge, end)) * 0.5
    return np.where(good.any(axis=1), mode, 0)


def candidates(z, w, d):
    """Compute all fixed per-ray choices and evidence before looking at the answer."""
    n = np.count_nonzero(z, axis=1)
    if not np.all(n >= 3):
        raise ValueError("at least three source hits required")
    order = np.argsort(z, axis=1, kind="stable")
    sorted_z = np.take_along_axis(z, order, axis=1)
    median = sample(sorted_z, z.shape[1] - 1 - (n // 2))
    strongest = np.where(w.max(axis=1) > 0, sample(z, np.argmax(w, axis=1)), d)
    weighted = weighted_median(z, w, order, d)
    close = (z > 0) & (z >= 0.65 * d[:, None])
    near_weight = np.where(close, w, 0)
    guarded = weighted_median(z, near_weight, order, d)
    winner = np.argmax(near_weight, axis=1)
    peak = sample(near_weight, winner)
    single = np.where(peak > 0, sample(z, winner), d)
    mode = foreground(sorted_z, n)
    front = (z >= 0.75 * mode[:, None]) & (mode[:, None] > 0) & (z > 0)
    front_weight = np.where(front, w, 0)
    consensus = weighted_median(z, front_weight, order, d)

    def from_near(fraction):
        return sample(sorted_z, -np.ceil(n * fraction).astype(int))

    band = z >= 0.93 * from_near(0.30)[:, None]
    quantile = weighted_median(z, np.where(band, w, 0), order, d)
    scale = (0.5 + guarded * 0.015)[:, None]
    weighted_support = near_weight / (1 + np.square((z - guarded[:, None]) / scale))
    mass = weighted_support.sum(axis=1)
    robust = np.where(
        mass > 1e-7, (z * weighted_support).sum(axis=1) / np.maximum(mass, 1e-7), d
    )
    delta = np.abs(z - consensus[:, None])
    residual = np.minimum(delta, 12) * front
    choices = (
        d,
        sorted_z[:, -1],
        median,
        strongest,
        weighted,
        guarded,
        single,
        consensus,
        quantile,
        robust,
    )
    cues = (
        n,
        close.sum(axis=1) / n,
        front.sum(axis=1) / n,
        winner / (z.shape[1] - 1),
        peak,
        from_near(0.90) - d,
        from_near(0.10) - d,
        mode - d,
        (delta <= 1.0).sum(axis=1) / n,
        residual.sum(axis=1) / np.maximum(1, front.sum(axis=1)),
        w.sum(axis=1) / n,
        w.max(axis=1) - w.sum(axis=1) / n,
    )
    return np.column_stack(choices), np.column_stack(cues)


def propose(coarse, evidence):
    """All methods preserve the original mask and carry through sparse areas."""
    eligible = np.flatnonzero(np.count_nonzero(evidence.values, axis=1) >= 3)
    indices = evidence.indices[eligible]
    data = np.empty((len(indices), len(CANDIDATES) + len(CONTEXT)), np.float32)
    for start in range(0, len(indices), 8192):
        part = slice(start, start + 8192)
        keep = eligible[part]
        originals = coarse.disparity.ravel()[indices[part]]
        values, cues = candidates(
            evidence.values[keep], evidence.weights[keep], originals
        )
        data[part, : len(CANDIDATES) - 2] = values
        data[part, len(CANDIDATES) : -2] = cues
    for key in ("guarded", "front"):
        image = coarse.disparity.copy()
        source = data[:, CANDIDATES.index(key)]
        image.ravel()[indices] = source
        local = cv.medianBlur(image, 5).ravel()[indices]
        local = np.where(local > 0, local, source)
        data[:, CANDIDATES.index("local_" + key)] = local
        data[:, len(CANDIDATES) + CONTEXT.index(key + "_edge")] = np.abs(source - local)
    if not np.isfinite(data).all() or np.any(data[:, : len(CANDIDATES)] <= 0):
        raise ValueError("invalid close-view estimates")
    return Proposals(indices, data)
