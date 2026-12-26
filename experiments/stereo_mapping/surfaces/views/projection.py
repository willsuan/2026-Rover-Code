"""Query-conditioned features from measured disks, poses and projected neighbors."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np

from stereo_odometry.motion import invert, transform

from ...cpu import predict
from .. import CUTOFF, FEATURES as DISK, RETAIN, compare, scan
from . import FEATURES, METHODS


@dataclass(frozen=True)
class Prepared:
    surface: scan.Surface
    prior: np.ndarray
    retrained: np.ndarray


@dataclass(frozen=True)
class View:
    mapped: scan.Projection
    scores: dict
    masks: dict
    elapsed: dict


def views(poses):
    """Six earlier requests plus two larger prescribed rotations."""
    yield from scan.requested(poses)
    for direction, i in ((-1, 15), (1, 40)):
        yaw = -direction * 0.38
        c, s = math.cos(yaw), math.sin(yaw)
        x = direction * 1.35
        offset = transform(np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), [x, -0.22, 0])
        pose = poses[i] @ offset
        yield scan.Query(i, x, pose, invert(pose) @ poses[0])


def prepare(surface, models):
    """Compute the two camera-independent baselines once per cloud."""
    return Prepared(
        surface,
        models["prior"].predict(surface.features),
        models["retrained"].predict(surface.features),
    )


def neighbors(disparity, x, y, gx, gy, scale):
    """Test local depth consistency against the winning disk's tilted plane."""
    z = cv.copyMakeBorder(disparity, 4, 4, 4, 4, cv.BORDER_CONSTANT)
    d = disparity[y, x]
    result = []
    for k in (1, 4):
        closer, farther, found = (np.zeros_like(d) for _ in range(3))
        for i, j in ((k, 0), (-k, 0), (0, k), (0, -k)):
            observed = z[y + 4 + j, x + 4 + i]
            expected = d + i * gx + j * gy
            valid = (observed > 0) & (expected > 0)
            residual = np.where(valid, (observed - expected) / scale, 0)
            closer += np.clip(residual, 0, 4)
            farther += np.clip(-residual, 0, 4)
            found += valid
        result.extend((closer / np.maximum(found, 1), farther / np.maximum(found, 1)))
    return result


def features(surface, prior, mapped, pose, camera):
    """All rows are nearest hits in raster order. Missing pixels stay missing."""
    support = mapped.support
    winners = mapped.winner[support]
    if not len(winners):
        raise ValueError("empty query")
    indices = np.flatnonzero(support)
    x, y = indices % camera.width, indices // camera.width
    cloud = surface.points[winners]
    r = np.asarray(pose[:3, :3], np.float32)
    t = np.asarray(pose[:3, 3], np.float32)
    q = cloud[:, :3] @ r.T + t
    n = cloud[:, 8:11] @ r.T
    d = mapped.disparity[support]
    fb = camera.f_px * camera.baseline_m
    direction = np.column_stack(
        (
            (x - camera.cx_px) / camera.f_px,
            (y - camera.cy_px) / camera.f_px,
            np.ones(len(x)),
        )
    ).astype(np.float32)
    radius = cloud[:, 5]
    radial = np.linalg.norm(direction * (fb / d)[:, None] - q, axis=1) / radius
    incidence = -np.sum(direction * n, axis=1) / np.linalg.norm(direction, axis=1)
    pixel_radius = radius * camera.f_px / q[:, 2]
    # A calibrated plane has disparity affine in pixel coordinates.
    # d(u,v) = f B dot(n, ray(u,v)) / dot(n, centre).
    plane = np.minimum(-1e-6, np.sum(n * q, axis=1))
    gx, gy = (camera.baseline_m * n[:, k] / plane for k in (0, 1))
    scale = np.clip(d * 0.1, 0.1, 1.0)
    mask = support.astype(np.float32)
    probabilities = mapped.image(prior)
    prob = np.clip(probabilities[support], 1e-5, 1 - 1e-5)
    median = cv.medianBlur(mapped.disparity, 5)[support]

    def box(image, size):
        return cv.blur(image, (size, size), borderType=cv.BORDER_CONSTANT)[support]

    def source(name):
        return surface.features[winners, DISK.index(name)]

    cues = (
        np.log(prob / (1 - prob)),
        source("vote"),
        source("confidence"),
        source("agreement"),
        source("parallax"),
        source("edge"),
        d,
        np.log(pixel_radius),
        np.clip(radial, 0, 1),
        incidence,
        source("peak_incidence") - incidence,
        box(mask, 3),
        box(mask, 9),
        box(probabilities, 5) / np.maximum(box(mask, 5), 1e-4),
        np.where(median > 0, np.minimum(4, np.abs(d - median) / scale), 0),
        *neighbors(mapped.disparity, x, y, gx, gy, scale),
    )
    array = np.column_stack(cues).astype(np.float32, copy=False)
    if array.shape != (len(x), len(FEATURES)) or not np.isfinite(array).all():
        raise ValueError("invalid view-dependent evidence")
    return array


def penalty(prior, data):
    def cue(name):
        return data[:, FEATURES.index(name)]

    risk = (
        0.05 * np.clip(1 - cue("incidence"), 0, 1)
        + 0.10 * cue("radial_fraction")
        + 0.12 * (1 - cue("support3"))
        + 0.10 * np.minimum(1, cue("closer1") + cue("farther1"))
    )
    return prior / (1 + risk)


def predict_view(prepared, pose, camera, model):
    start = predict.timestamp()
    mapped = scan.render(prepared.surface, pose, camera)
    hit = mapped.winner[mapped.support]
    raster = predict.timestamp()
    if not len(hit):
        return None
    data = features(prepared.surface, prepared.prior, mapped, pose, camera)
    sample = predict.timestamp()
    view = model.predict(data)
    finish = predict.timestamp()
    prior = prepared.prior[hit]
    scores = dict(
        prior=prior,
        penalty=penalty(prior, data),
        retrained=prepared.retrained[hit],
        view=view,
    )
    n = int(RETAIN * len(hit))
    masks = {k: compare.retained(scores[k], n) for k in METHODS}
    masks.update({k + "95": scores[k] >= CUTOFF for k in METHODS})
    masks["all"] = np.ones(len(hit), bool)
    timing = dict(
        raster=predict.duration(start, raster),
        features=predict.duration(raster, sample),
        filter=predict.duration(sample, finish),
    )
    return View(mapped, scores, masks, timing)
