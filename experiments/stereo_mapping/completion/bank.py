"""Candidate colors from previous stereo and the current left, only outside support."""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .. import rays


CANDIDATES = (
    "carry",
    "rotation",
    "previous",
    "current",
    "old_left",
    "background_right",
    "background_left",
    "foreground_right",
    "foreground_left",
    "clamped_previous",
    "copy_left",
    "blurred_previous",
)
CONTEXT = (
    "x",
    "y",
    "measured",
    "distance",
    "weight",
    "nearest",
    "minimum",
    "maximum",
    "spread",
    "left_edge",
    "old_dx",
    "old_dy",
    "prior_motion",
    "prior_stereo",
    "change",
    "old_detail",
    "current_detail",
    "tracks",
    "inliers",
    "fit_error",
)
COLUMNS = CANDIDATES + tuple("valid_" + k for k in CANDIDATES) + CONTEXT
N = len(CANDIDATES)


@dataclass(frozen=True)
class Samples:
    indices: np.ndarray
    border: np.ndarray
    data: np.ndarray


def gather(image, u, v):
    """Keep both remap dimensions short, including frames with >32k holes."""
    shape = ((len(u) + 255) // 256, 256)

    def coords(a):
        m = np.zeros(shape, np.float32)
        m.ravel()[: len(a)] = a
        return m

    return cv.remap(
        image, coords(u), coords(v), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    ).ravel()[: len(u)]


def extend(depth, indices):
    """Temporary disparity hypotheses. None is part of measurement or fusion."""
    unknown = (depth.d == 0).astype(np.uint8)
    if unknown.all():
        return tuple(np.zeros(len(indices), np.float32) for _ in range(5))
    distance, label = cv.distanceTransformWithLabels(
        unknown, cv.DIST_L2, cv.DIST_MASK_5, labelType=cv.DIST_LABEL_PIXEL
    )
    measured = depth.valid
    table = np.zeros(int(label.max()) + 1, np.int32)
    table[label[measured]] = np.flatnonzero(measured)
    near = table[label.ravel()[indices]]
    d = depth.d.ravel()[near]
    weight = depth.weight.ravel()[near]
    window = np.ones((13, 13), np.uint8)
    lower = cv.erode(np.where(measured, depth.d, 1e6), window).ravel()[indices]
    upper = cv.dilate(depth.d, window).ravel()[indices]
    return (
        d,
        weight,
        distance.ravel()[indices],
        np.minimum(lower, d),
        np.maximum(upper, d),
    )


def describe(previous, left, step, *, rng=None, limit=None):
    """No current right argument. The old pixel is always an available donor."""
    cam = previous.camera
    depth = step.right_prior
    w, h = cam.width, cam.height
    x_grid = np.arange(w, dtype=np.float32)
    missing = ~depth.valid | (x_grid + depth.d >= w - 1)
    ids = np.flatnonzero(missing)
    if limit is not None and len(ids) > limit:
        ids = np.sort(rng.choice(ids, limit, replace=False))
    if not len(ids):
        raise ValueError("empty missing region")
    border = depth.valid.ravel()[ids]
    x = (ids % w).astype(np.float32)
    y = (ids // w).astype(np.float32)
    d, mass, distance, far, near = extend(depth, ids)
    inv = rays.backward(cam, step.pose.current_from_previous, x, y)
    now = left.astype(np.float32)
    old = previous.right.astype(np.float32)
    carry = old.ravel()[ids]
    values = []
    valid = []

    def add(name, amount, mask):
        if name != CANDIDATES[len(values)]:
            raise ValueError("candidate order")
        values.append(np.where(mask, amount, carry))
        valid.append(mask)

    def inside(a, b):
        return (a >= 0) & (a < w - 1) & (b >= 0) & (b < h - 1)

    all_sites = np.ones(len(ids), bool)
    add("carry", carry, all_sites)
    # At zero disparity the camera translation drops out of the transport.
    _, rx, ry, _ = inv(np.zeros_like(d))
    rotated = gather(old, rx, ry)
    add("rotation", rotated, inside(rx, ry))
    a, b, v, front = inv(d)
    old_ok = inside(b, v) & front
    x_now = x + d
    current_ok = (x_now < w - 1) & (d > 0)
    old_value = gather(old, b, v)
    new_value = gather(now, x_now, y)
    old_left = gather(previous.left.astype(np.float32), a, v)
    add("previous", old_value, old_ok)
    add("current", new_value, current_ok)
    add("old_left", old_left, inside(a, v) & front)
    for layer, label in ((far, "background"), (near, "foreground")):
        _, u0, v0, positive = inv(layer)
        add(label + "_right", gather(old, u0, v0), inside(u0, v0) & positive)
        u = x + layer
        add(label + "_left", gather(now, u, y), (u < w - 1) & (layer > 0))
    add("clamped_previous", old_value, front & ~old_ok)
    add("copy_left", now.ravel()[ids], all_sites)
    smoothed = gather(cv.blur(old, (5, 5)), b, v)
    add("blurred_previous", smoothed, old_ok)
    pose = step.pose
    extra = [
        x,
        y,
        border,
        np.minimum(distance, 96),
        mass,
        d,
        far,
        near,
        near - far,
        np.clip(w - 1 - x_now, -96, 96),
        np.clip(b - x, -64, 64),
        np.clip(v - y, -64, 64),
        np.abs(old_value - rotated),
        np.abs(old_value - old_left),
        np.abs(old_value - new_value),
        np.abs(old_value - smoothed),
        np.abs(new_value - gather(cv.blur(now, (5, 5)), x_now, y)),
    ]
    data = np.empty((len(ids), len(COLUMNS)), np.float32)
    data[:, :-3] = np.column_stack(values + valid + extra)
    data[:, -3:] = [pose.tracks, pose.inliers, pose.median_px]
    if not np.isfinite(data).all():
        raise ValueError("nonfinite completion input")
    return Samples(ids, border, data)


def controls(data):
    """Fixed geometric choices with explicit fallback order."""
    carry = data[:, 0]
    rotation = np.where(data[:, N + 1] > 0, data[:, 1], carry)
    old = np.where(data[:, N + 2] > 0, data[:, 2], rotation)
    current = np.where(data[:, N + 3] > 0, data[:, 3], old)
    return dict(carry=carry, rotation=rotation, previous=old, current=current)
