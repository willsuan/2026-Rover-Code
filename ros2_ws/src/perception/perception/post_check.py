"""Photometric and location vetoes on a fitted vertical prism.

A second black square can be visible even if the dictionary decoder missed
it, for example at a seam or under blur. It can veto an estimate. It can
never supply an ID, measurement or positive detection.
"""

from __future__ import annotations

import math
import cv2 as cv
import numpy as np

from . import post_fit
from .post_observation import Rejected

UNIT = np.array([[0.0, 0.0], [6.0, 0.0], [6.0, 6.0], [0.0, 6.0]], np.float32)
COORDS = np.arange(8, dtype=np.float32) - 0.5
CELLS = np.stack(np.meshgrid(COORDS, COORDS), axis=2)
BORDER = np.ones((8, 8), bool)
BORDER[1:-1, 1:-1] = False
RIM = np.zeros((8, 8), bool)
RIM[1:-1, 1:-1] = True
RIM[2:-2, 2:-2] = False

NORMAL = np.linspace(-2.15, 2.15, 19, dtype=np.float32)
CENTER = (NORMAL[:-1] + NORMAL[1:]) * 0.5
ALONG = np.linspace(0.18, 0.82, 15, dtype=np.float32)

for constant in (UNIT, CELLS, BORDER, RIM, NORMAL, CENTER, ALONG):
    constant.flags.writeable = False


def square(gray, points):
    """Require a dark rim, a bright quiet zone and nonuniform interior."""
    H = cv.getPerspectiveTransform(UNIT, points)
    xy = cv.perspectiveTransform(CELLS, H)
    colors = cv.remap(gray, xy, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    white, black = colors[BORDER], colors[RIM]
    high, low = float(np.median(white)), float(np.median(black))
    if high - low < 19.0:
        return False
    mid = (high + low) * 0.5
    return bool(
        np.count_nonzero(white > mid) >= 21
        and np.count_nonzero(black < mid) >= 16
        and 2 <= np.count_nonzero(colors[2:-2, 2:-2] > mid) <= 14
    )


def unexplained(gray, k, center, face_m):
    """Find additional marker-like contours outside the measured prism."""
    x, y, z = center
    # Enclose all three faces for this axis, including both visible sides.
    # Project the outer bounding box. Include a small image-space allowance.
    width = face_m / math.sqrt(3.0)
    if z - width < 0.10:
        raise Rejected("prism_depth")
    projected = np.array(
        [
            [k.cx + k.fx * (x + a) / (z + b), k.cy + k.fy * (y + c) / (z + b)]
            for a in (-width, width)
            for b in (-width, width)
            for c in (-face_m / 2, face_m / 2)
        ]
    )
    lower, upper = projected.min(0) - 3.0, projected.max(0) + 3.0
    return any(_extra(gray, lower, upper, window, k.fy) for window in (11, 21))


def _extra(gray, lower, upper, window, fy):
    # Adaptive threshold on native luminance. Its connected components
    # need not have an ArUco code or even be accepted by the decoder.
    mask = cv.adaptiveThreshold(
        gray, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, window, 6
    )
    contours, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    count = 0
    for contour in contours:
        if len(contour) < 4 or abs(cv.contourArea(contour)) < 95.0:
            continue
        x0, y0, w, h = cv.boundingRect(contour)
        u, v = x0 + 0.5 * w, y0 + 0.5 * h
        if lower[0] <= u <= upper[0] and lower[1] <= v <= upper[1]:
            continue
        if h < 12 or w < 5 or w > h * 1.65 or h > 5.0 * w:
            continue
        perimeter = cv.arcLength(contour, True)
        approx = cv.approxPolyDP(contour, 0.036 * perimeter, True)
        if len(approx) != 4 or not cv.isContourConvex(approx):
            continue
        count += 1
        if count > 128:
            raise Rejected("clutter")
        corners = approx.reshape(4, 2).astype("f4")
        lengths = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
        if lengths.min() < 5.0 or lengths.max() > 4.0 * lengths.min():
            continue
        # A vertical marker in the leveled image needs two nearly vertical
        # opposite sides. Reject accidental diamonds in textured ground.
        sides = np.abs(corners - np.roll(corners, -1, axis=0))
        vertical = (sides[:, 0] <= np.maximum(2.0, 0.105 * sides[:, 1])) & (
            sides[:, 1] >= max(12.0, fy * 0.15 / 6.5)
        )
        if not (vertical[:2] & vertical[2:]).any():
            continue
        if square(gray, corners):
            return True
    return False


def face_pixels(k, estimate, edge_m, face_m):
    """Project the dominant physical face, without using detected corners."""
    n, t = post_fit.basis(estimate.yaw_rad)
    center = np.asarray(estimate.optical_m) - n * (face_m / (2 * math.sqrt(3.0)))
    a, b = post_fit.CORNERS.T * (edge_m * 0.5)
    points = center + a[:, None] * t
    points[:, 1] += b
    uv = points @ k.matrix().T
    return np.asarray(uv[:, :2] / uv[:, 2:], np.float32)


def edge_offsets(gray, pixels):
    """Locate white-to-black steps on the predicted upper and lower edges."""
    start = pixels[[0, 2]]
    sides = pixels[[1, 3]] - start
    lengths = np.linalg.norm(sides, axis=1)
    if np.min(lengths) < 9.0:
        raise Rejected("edge_support")
    inward = np.column_stack([-sides[:, 1], sides[:, 0]]) / lengths[:, None]
    if np.min(abs(inward[:, 1])) < 0.75:
        raise Rejected("edge_slant")
    centers = start[:, None] + ALONG[None, :, None] * sides[:, None]
    queries = (
        centers[:, :, None, :] + NORMAL[None, None, :, None] * inward[:, None, None, :]
    )
    values = cv.remap(
        gray,
        queries.reshape(-1, len(NORMAL), 2),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).reshape(2, len(ALONG), -1)
    gradient = np.maximum(0.0, -np.diff(values.astype(float), axis=2))
    strength = gradient.sum(axis=2)
    good = strength >= 25.0
    if np.min(good.sum(1)) < 10:
        raise Rejected("edge_contrast")
    delta = gradient @ CENTER / np.maximum(strength, 1.0)
    return np.array(
        [np.median(row[ok]) for row, ok in zip(delta, good, strict=True)]
    ) / abs(inward[:, 1])


def screen(estimate, gray, k, edge_m, face_m):
    try:
        if unexplained(gray, k, estimate.optical_m, face_m):
            raise Rejected("unexplained_square")
        pixels = face_pixels(k, estimate, edge_m, face_m)
        shifts = edge_offsets(gray, pixels)
        height = np.mean(pixels[2:, 1]) - np.mean(pixels[:2, 1])
        if (
            height <= 0.0
            or abs(shifts.sum()) > 0.012 * height
            or np.max(abs(shifts)) > 0.95
        ):
            raise Rejected("edge_scale")
    except cv.error as exc:
        raise Rejected("screen_image") from exc
    return estimate


def observe(gray, depth, k, marker_id, edge_m=0.15, face_m=0.20, *, baseline=0.12):
    fitted = post_fit.observe(
        gray, depth, k, marker_id, edge_m, face_m, baseline=baseline
    )
    return screen(fitted, gray, k, edge_m, face_m)
