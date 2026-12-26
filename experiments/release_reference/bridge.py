"""Cross-check the measured raised bridge against an independent joint survey.

No actuator commands or tool goal enter this test. Only the calibrated arm,
encoder readout and the paired camera depth are needed.
"""

from __future__ import annotations
from dataclasses import dataclass
from math import cos, sin
from pathlib import Path

import numpy as np
from grip_depth.pair_review import geometry
from optical_release.detector import validate
from rover_replay.manip.arm import Model
from rover_replay.records import digest, parse


SURVEY = "9ce730abcdbeaadc6269d01da21cbd1ee6fb4e554f6af2c1d3d688ca0c6c0272"
# Surveyed bench origin in the base frame. Axes remain parallel.
ORIGIN_MM = np.array([500.0, 83.0, 260.0])
HALF = np.array([50.0, 23.0])
MAX_SHIFT = 24
STEP_MM = 0.5
GRID = np.arange(-MAX_SHIFT, MAX_SHIFT + STEP_MM / 2, STEP_MM)
BAND_MM = 5.5
MIN_PIXELS = 70
MIN_IOU = 0.60
MAX_DISPLACEMENT_MM = 3.5


def issued():
    raw = Path(__file__).with_name("survey.json").read_bytes()
    data = parse(raw)
    if digest(raw) != SURVEY or data["source"] != "synthetic":
        raise ValueError("expected separate synthetic arm survey")
    arm = data["fit"]["arm"]
    return Model(**dict(arm, zero=tuple(arm["zero"])))


@dataclass(frozen=True)
class Face:
    center: np.ndarray
    normal: np.ndarray
    axes: np.ndarray


def predict(arm, q):
    """Top face in the local table frame, in mm. Normal points into the bridge."""
    measured = tuple(q)
    tip = arm.forward(measured)
    yaw = measured[0] + arm.zero[0]
    x = np.array(tip.axis)
    lateral = np.array([-sin(yaw), cos(yaw), 0.0])
    y = cos(tip.roll) * lateral + sin(tip.roll) * np.cross(x, lateral)
    z = np.cross(x, y)
    center = 1000 * np.array(tip.tip) - ORIGIN_MM - 44 * x
    return Face(center, x, np.column_stack((y, z)))


def visibility(face, camera, frames):
    """Intersect image rays with the predicted face plane.

    Closer surfaces hide the measurement. A farther range is evidence that
    the top face was absent on that ray. No simulated segmentation is used.
    """
    _, _, f, rig = geometry(camera)
    origin = -1000 * rig.rotation.T @ rig.translation
    offset = face.center - origin
    u = (np.arange(160) - 79.5) / f
    # Broadcast the plane intersection before materializing 3D points.
    n = rig.rotation @ face.normal
    projected = u[None, :] * n[0] + u[:, None] * n[1] + n[2]
    distance = offset @ face.normal
    if distance <= 150.0 or projected.max() <= 0.1:
        return np.empty((0, 2)), np.empty(0, bool), 0, np.empty((0, 2))
    z = distance / np.maximum(0.1, projected)
    basis = rig.rotation @ face.axes
    centers = offset @ face.axes
    grid = []
    for j in range(2):
        grid.append(
            z * (u[None, :] * basis[0, j] + u[:, None] * basis[1, j] + basis[2, j])
            - centers[j]
        )
    mask = (
        (projected > 0.1)
        & (np.abs(grid[0]) <= HALF[0] + MAX_SHIFT)
        & (np.abs(grid[1]) <= HALF[1] + MAX_SHIFT)
    )
    mask &= np.isfinite(frames).sum(0) >= 3
    if not mask.any():
        return np.empty((0, 2)), np.empty(0, bool), 0, np.empty((0, 2))
    observed = 1000 * np.nanmedian(frames[:, mask], axis=0)
    delta = (observed - z[mask]) * projected[mask]
    valid = delta >= -BAND_MM
    samples = np.column_stack((grid[0][mask], grid[1][mask]))[valid]
    # A visible side wall can lie just behind the top plane and still meet
    # the depth band. Project through that band and enclose the short segment
    # in a rectangle. This slightly overestimates support at corners.
    rays = samples @ face.axes.T + offset
    travel = BAND_MM * (rays @ face.axes) / (rays @ face.normal)[:, None]
    return samples, delta[valid] <= BAND_MM, int((~valid).sum()), travel


def rectangles(points, mask, travel):
    """Count support for every offset via four corner updates per ray."""
    n = len(GRID)
    raster = np.zeros((n + 1, n + 1), np.int32)
    cells = points[mask]
    end = cells + travel[mask]
    a, b = np.searchsorted(GRID, np.minimum(cells, end) - HALF, side="left").T
    c, d = np.searchsorted(GRID, np.maximum(cells, end) + HALF, side="right").T
    for i, j, w in ((a, b, 1), (a, d, -1), (c, b, -1), (c, d, 1)):
        np.add.at(raster, (i, j), w)
    return raster.cumsum(0).cumsum(1)[:-1, :-1]


def score(points, mask, counts, travel):
    observed = int(mask.sum())
    if observed < MIN_PIXELS:
        return dict(reason="insufficient_face", pixels=observed, eyes=counts)
    inside = rectangles(points, mask, travel)
    extra = rectangles(points, ~mask, travel)
    # Missing foreground plus excess predicted foreground. Known background
    # includes absent rays and excludes blocked or sparse measurements.
    error = observed - inside + extra
    best = np.unravel_index(np.argmin(error), error.shape)
    iou = inside[best] / (observed + extra[best])
    near = np.argwhere(error <= error[best] + max(3, round(0.015 * observed)))
    offsets = GRID[near]
    lengths = np.linalg.norm(offsets, axis=1)
    maximum = float(lengths.max())
    reason = (
        "weak_face"
        if iou < MIN_IOU
        else "consistent"
        if maximum <= MAX_DISPLACEMENT_MM
        else "ambiguous"
        if lengths.min() <= MAX_DISPLACEMENT_MM
        else "mismatch"
    )
    return dict(
        reason=reason,
        pixels=observed,
        eyes=counts,
        iou=float(iou),
        best_mm=[float(GRID[i]) for i in best],
        minimum_mm=float(lengths.min()),
        maximum_mm=maximum,
        near=len(near),
        mistakes=int(error[best]),
    )


def check(cameras, depth, arm, q):
    validate(cameras, depth)
    if q is None or arm is None:
        return dict(reason="unavailable")
    if not arm.within(tuple(q)):
        return dict(reason="joint_limit")
    face = predict(arm, q)
    if face.normal[2] > -0.95 or not 100 <= face.center[2] <= 240:
        return dict(reason="unsupported_pose")
    views = [visibility(face, c, z) for c, z in zip(cameras, depth, strict=True)]
    counts = [
        dict(visible=int(mask.sum()), background=int((~mask).sum()), occluded=blocked)
        for _, mask, blocked, _ in views
    ]
    result = score(
        np.vstack([v[0] for v in views]),
        np.concatenate([v[1] for v in views]),
        counts,
        np.vstack([v[3] for v in views]),
    )
    return dict(center_mm=face.center.tolist(), axes=face.axes.tolist(), **result)
