"""Sparse reciprocal patch labels from two actual exposures. No predicted inputs."""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from stereo_quality.data import Images


@dataclass(frozen=True)
class Sites:
    indices: np.ndarray
    disparity: np.ndarray
    strict: np.ndarray
    corners: int


def peak(template, strip, reverse=False):
    """Fit a local parabola only at a sharp, unambiguous, interior maximum."""
    score = cv.matchTemplate(strip, template, cv.TM_CCOEFF_NORMED).ravel()
    if reverse:
        score = score[::-1]
    j = int(score.argmax())
    if not 0 < j < len(score) - 1:
        return None
    a, b, c = float(score[j - 1]), float(score[j]), float(score[j + 1])
    curvature = 2 * b - a - c
    if b < 0.85 or curvature <= 0.015:
        return None
    alternative = max(
        float(score[: max(0, j - 2)].max(initial=-1)),
        float(score[j + 3 :].max(initial=-1)),
    )
    if b - alternative < 0.08:
        return None
    return j, j + 0.5 * (c - a) / curvature, b >= 0.94 and b - alternative >= 0.15


def reciprocal(pair: Images):
    """Use the current right image to choose the checked pixels, never to predict."""
    left, right = pair.left, pair.right
    if pair.camera.offset_px != 0 or any(
        image.shape != pair.camera.shape or image.dtype != np.uint8
        for image in (left, right)
    ):
        raise ValueError("aligned rectified 8-bit images required")
    points = cv.goodFeaturesToTrack(
        right, maxCorners=480, qualityLevel=0.01, minDistance=9, blockSize=5
    )
    if points is None:
        points = np.empty((0, 1, 2), np.float32)
    h, w = right.shape
    r = 5
    cap = min(96, pair.camera.span)
    indices, disparities, strict = [], [], []
    for x, y in points.reshape(-1, 2).astype(int).tolist():
        if x < r or y < r or x + r >= w or y + r >= h:
            continue
        rows = slice(y - r, y + r + 1)
        forward = peak(
            right[rows, x - r : x + r + 1],
            left[rows, x - r : min(w, x + r + cap + 1)],
        )
        if forward is None:
            continue
        shift, disparity, strong = forward
        u = x + shift
        reverse = peak(
            left[rows, u - r : u + r + 1],
            right[rows, max(0, u - r - cap) : u + r + 1],
            reverse=True,
        )
        if reverse is None or abs(reverse[1] - disparity) > 0.4:
            continue
        indices.append(y * w + x)
        disparities.append(disparity)
        strict.append(strong and reverse[2] and abs(reverse[1] - disparity) <= 0.2)
    return Sites(
        np.asarray(indices, np.intp),
        np.asarray(disparities, np.float32),
        np.asarray(strict, bool),
        len(points),
    )
