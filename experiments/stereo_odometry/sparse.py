"""Four rectified views to sparse feature observations, without pose inputs."""

from __future__ import annotations
from dataclasses import dataclass

import cv2 as cv
import numpy as np
from stereo_quality.data import Images


@dataclass(frozen=True)
class Tracks:
    left: np.ndarray
    next_left: np.ndarray
    disparity: np.ndarray
    next_disparity: np.ndarray
    fb: np.ndarray

    def __len__(self):
        return len(self.left)

    def subset(self, mask):
        return Tracks(
            *(
                a[mask]
                for a in (
                    self.left,
                    self.next_left,
                    self.disparity,
                    self.next_disparity,
                    self.fb,
                )
            )
        )


def corners(image, max_points=600):
    if not 50 <= max_points <= 3000:
        raise ValueError("feature_budget")
    points = cv.goodFeaturesToTrack(
        image, maxCorners=max_points, qualityLevel=0.008, minDistance=9, blockSize=5
    )
    if points is None:
        return np.empty((0, 2), np.float32)
    return points.reshape(-1, 2)


def flow(a, b, p, initial=None):
    if not len(p):
        return p, np.empty(0, bool)
    v = p.reshape(-1, 1, 2).astype(np.float32)
    seed = None if initial is None else initial.reshape(-1, 1, 2).astype(np.float32)
    flags = 0 if initial is None else cv.OPTFLOW_USE_INITIAL_FLOW
    q, good, _ = cv.calcOpticalFlowPyrLK(
        a,
        b,
        v,
        seed,
        winSize=(21, 21),
        maxLevel=4,
        flags=flags,
        criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 30, 0.01),
        minEigThreshold=1e-4,
    )
    q = q.reshape(-1, 2)
    ok = good.ravel().astype(bool) & np.isfinite(q).all(axis=1)
    ok &= (
        (q[:, 0] >= 6)
        & (q[:, 0] < b.shape[1] - 6)
        & (q[:, 1] >= 6)
        & (q[:, 1] < b.shape[0] - 6)
    )
    return q, ok


def track(a, b, p, *, initial=None):
    q, valid = flow(a, b, p, initial)
    back, reverse = flow(b, a, q[valid])
    delta = np.linalg.norm(back - p[valid], axis=1)
    keep = reverse & (delta <= 1.1)
    return p[valid][keep], q[valid][keep], delta[keep]


def disparities(images: Images, locations):
    """Horizontal normalized correlation with subpixel peak and ambiguity checks.

    Both patches are sampled at the same fractional pixel origins. An enclosing
    search window includes zero disparity to reject far or unsupported matches.
    """
    radius = 5
    side = radius * 2 + 1
    span = min(128, images.camera.span)
    width = images.camera.width
    height = images.camera.height
    results = np.full(len(locations), np.nan)
    for i, (x0, y0) in enumerate(locations):
        x, y = float(x0), float(y0)
        n = min(span, int(x) - radius - 1)
        if (
            n < 6
            or x + radius + 1 >= width
            or y < radius + 1
            or y + radius + 1 >= height
        ):
            continue
        left = cv.getRectSubPix(images.left, (side, side), (x, y))
        search = cv.getRectSubPix(images.right, (side + n, side), (x - n * 0.5, y))
        scores = cv.matchTemplate(search, left, cv.TM_CCOEFF_NORMED).ravel()[::-1]
        j = int(np.argmax(scores))
        if not 2 <= j < n or scores[j] < 0.72:
            continue
        mid = float(scores[j])
        other = max(
            scores[: max(j - 2, 0)].max(initial=-1.0), scores[j + 3 :].max(initial=-1.0)
        )
        if mid - other < 0.055:
            continue
        a, b = float(scores[j - 1]), float(scores[j + 1])
        curvature = 2 * mid - a - b
        if curvature < 0.015:
            continue
        d = j + 0.5 * (b - a) / curvature
        if d + images.camera.offset_px > 1.5:
            results[i] = d
    return results


def match(a: Images, b: Images, *, budget=600):
    if a.camera != b.camera:
        raise ValueError("camera_changed")
    p, q, fb = track(a.left, b.left, corners(a.left, budget))
    disp = disparities(a, p)
    ok = np.isfinite(disp)
    return Tracks(
        p[ok].astype(float),
        q[ok].astype(float),
        disp[ok],
        disparities(b, q[ok]),
        fb[ok].astype(float),
    )
