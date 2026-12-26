"""Independently recompute per-frame free-space probes for selected display rays."""

from __future__ import annotations
import numpy as np

from stereo_odometry.motion import invert
from ... import quarry
from .. import scan
from . import TRACE

FRACTIONS = (0.17, 0.33, 0.50, 0.68, 0.82, 0.93)
STATUS = ("unmeasured", "free", "occluded", "surface")


def probe(source_from_query, calibration, depth, weight, index, prediction):
    """Reference implementation of the six path samples, including empty space."""
    p = source_from_query
    n, h, w = depth.shape
    f, cx, cy, fb = calibration
    d = np.float32(prediction)
    y, x = divmod(int(index), w)
    rx = (np.float32(x) - cx) / f
    ry = (np.float32(y) - cy) / f
    distance = fb / d
    rotation = (p[:, :, 0] * rx + p[:, :, 1] * ry + p[:, :, 2]) * distance
    fractions = np.asarray(FRACTIONS, np.float32)
    xyz = fractions[:, None, None] * rotation[None] + p[None, :, :, 3]
    z = xyz[:, :, 2]
    scale = f / np.maximum(z, np.float32(0.15))
    u = cx + scale * xyz[:, :, 0]
    v = cy + scale * xyz[:, :, 1]
    inside = (z >= np.float32(0.15)) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    selections = (
        np.arange(n)[None, :],
        np.where(inside, v + 0.5, 0).astype(int),
        np.where(inside, u + 0.5, 0).astype(int),
    )
    valid = inside & (weight[selections] > 0)
    target = fb / np.maximum(z, np.float32(0.15))
    residual = depth[selections] - target
    gate = np.clip(target * 0.018, 0.35, 0.9)
    free = valid & (residual < -gate)
    blocked = valid & (residual > gate)
    surface = valid & ~free & ~blocked
    opened = np.where(free, weight[selections], 0).sum(axis=1, dtype=float)
    values = [
        float(opened.min()),
        float(opened.mean()),
        float(np.mean(opened == 0)),
        float(np.max(blocked.sum(axis=1) / np.maximum(1, valid.sum(axis=1)))),
        float(surface.sum(axis=1).max()),
        float(opened[-1]),
    ]
    states = np.where(free, 1, np.where(blocked, 2, np.where(surface, 3, 0))).astype(
        np.uint8
    )
    direction = np.array([rx, ry, 1.0], np.float32)
    locations = fractions[:, None] * (direction * distance)
    return values, states, locations


def select(result, truth, unseen):
    """Show successes, missed surfaces and false confidence if present."""
    from ... import quality

    current = result.scene
    ids = current.indices
    good = quality.good(current.estimates["robust"], truth.ravel()[ids])
    path = result.masks["path"]["p30"]
    earlier = result.masks["frames"]["p30"]
    confidence = result.scores["path"]
    difference = confidence - result.scores["frames"]
    categories = {
        "rejected_error": (earlier & ~path & ~good, -difference),
        "recovered_hit": (path & ~earlier & good, difference),
        "introduced_error": (path & ~earlier & ~good, difference),
        "lost_hit": (earlier & ~path & good, -difference),
        "false_confidence": (result.masks["path"]["t95"] & ~good, confidence),
        "unseen_error": (path & unseen.ravel()[ids] & ~good, confidence),
    }
    return {
        k: int(np.argmax(np.where(mask, value, -np.inf)))
        for k, (mask, value) in categories.items()
        if mask.any()
    }


def describe(scene, result, request, truth, unseen):
    current = result.scene
    world = invert(request.camera_from_map)
    transforms = scan.transforms(scene.measured_from_map @ world)
    camera = quarry.CAMERA
    k = scan.calibration(camera)
    details = {}
    for category, row in select(result, truth, unseen).items():
        pixel = int(current.indices[row])
        y, x = divmod(pixel, camera.width)
        values, states, local = probe(
            transforms,
            k,
            scene.depth,
            scene.weight,
            pixel,
            current.estimates["robust"][row],
        )
        if not np.allclose(values, current.measures[row, -6:], atol=1e-5, rtol=5e-6):
            raise ValueError("independent path probe disagrees with native scan")
        positions = local @ world[:3, :3].T + world[:3, 3]
        details[category] = dict(
            x=x,
            y=y,
            reference=float(truth[y, x]),
            unseen=bool(unseen[y, x]),
            disparity={
                name: float(value[row]) for name, value in current.estimates.items()
            },
            score={name: float(score[row]) for name, score in result.scores.items()},
            path_evidence=dict(zip(TRACE[-6:], values, strict=True)),
            observations=states.tolist(),
            points_m=positions.tolist(),
        )
    return dict(fractions=list(FRACTIONS), status=list(STATUS), examples=details)
