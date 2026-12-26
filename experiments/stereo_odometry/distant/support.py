"""Independent angular-feature eligibility from a signed stereo correlation and tracking."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from stereo_odometry.devon import CAMERA as C

RADIUS = 6
BORDER = 13
FOCAL = C.f_px
FB = C.f_px * C.baseline_m
CENTER = np.array([C.cx_px, C.cy_px])


def corners(image):
    """Suppress duplicates locally, including weaker features away from the ground."""
    score = cv2.cornerMinEigenVal(image, blockSize=5, ksize=3)
    peak = cv2.dilate(score, np.ones((9, 9), np.uint8))
    y, x = np.nonzero((score >= peak) & (score >= (1.5 / 255) ** 2))
    keep = (
        (x >= BORDER) & (x < C.width - BORDER) & (y >= BORDER) & (y < C.height - BORDER)
    )
    return np.column_stack([x[keep], y[keep]]).astype(float)


def correlation(a, b, x, y, sign=1):
    """Positive rightward range in the other eye has sign -1."""
    r = RADIUS
    side = 2 * r + 1
    reach = min(128, int(x - r if sign == 1 else C.width - 1 - x - r))
    if reach < 5:
        return None
    template = cv2.getRectSubPix(a, (side, side), (float(x), float(y)))
    other = cv2.getRectSubPix(
        b, (side + reach + 4, side), (float(x - sign * (reach - 4) * 0.5), float(y))
    )
    score = cv2.matchTemplate(other, template, cv2.TM_CCOEFF_NORMED)[0]
    if sign == 1:
        score = score[::-1]
    i = int(np.argmax(score))
    v = float(score[i])
    if not 0 < i < len(score) - 1 or v < 0.80:
        return None
    if (i >= 3 and v - score[: i - 2].max() < 0.055) or (
        i + 3 < len(score) and v - score[i + 3 :].max() < 0.055
    ):
        return None
    lft, rgt = float(score[i - 1]), float(score[i + 1])
    curve = 2 * v - lft - rgt
    if curve < 0.012:
        return None
    return i - 4 + 0.5 * (rgt - lft) / curve, v, curve


def reciprocal(pair, x, y, d):
    if not RADIUS + 4 <= x - d < C.width - RADIUS - 4:
        return False
    reverse = correlation(pair.right, pair.left, x - d, y, -1)
    return reverse is not None and abs(d - reverse[0]) <= 0.4


def bearings(xy):
    return np.column_stack(((xy - CENTER) / FOCAL, np.ones(len(xy))))


def pixel(xyz):
    return xyz[:, :2] / xyz[:, 2:3] * FOCAL + CENTER


def columns(xy):
    if not len(xy):
        return 0
    return len(set(np.floor(xy[:, 0] * 6 / C.width).astype(int)))


def flow(a, b, p, q):
    options = dict(
        winSize=(17, 17),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        minEigThreshold=0.00005,
    )
    old = np.ascontiguousarray(p, "f4")
    pred = np.array(q, "f4", copy=True)
    current, valid, _ = cv2.calcOpticalFlowPyrLK(a, b, old, pred, **options)
    back, ok, _ = cv2.calcOpticalFlowPyrLK(b, a, current, old.copy(), **options)
    within = (
        (current[:, 0] >= BORDER)
        & (current[:, 0] < C.width - BORDER)
        & (current[:, 1] >= BORDER)
        & (current[:, 1] < C.height - BORDER)
    )
    keep = valid.ravel().astype(bool) & ok.ravel().astype(bool) & within
    keep &= (np.linalg.norm(back - p, axis=1) < 0.4) & (
        np.linalg.norm(current - q, axis=1) <= 5
    )
    return current.astype(float), keep


def consistency(a, b, p, q):
    old = cv2.getRectSubPix(a, (13, 13), tuple(p))
    new = cv2.getRectSubPix(b, (13, 13), tuple(q))
    return float(cv2.matchTemplate(new, old, cv2.TM_CCOEFF_NORMED)[0, 0])


@dataclass
class Tracks:
    anchor: np.ndarray
    disparity: np.ndarray
    current: np.ndarray
    next_disparity: np.ndarray

    def __len__(self):
        return len(self.anchor)


def observe(a, b, delta):
    """No old depth eligibility input and no metric use of signed angular matches."""
    rotation = delta[:3, :3]
    translation = delta[:3, 3]
    prior_m = 0.012 + 0.003 * np.linalg.norm(translation)
    points = corners(a.left)
    stereo = []
    for x, y in points:
        match = correlation(a.left, a.right, x, y)
        if match is not None:
            stereo.append([x, y, *match])
    seeds = np.asarray(stereo, float).reshape(-1, 5)
    p = seeds[:, :2]
    d = seeds[:, 2]
    rotated = bearings(p) @ rotation
    ray = rotated - (translation @ rotation) * d[:, None] / FB
    before = pixel(rotated)
    current = pixel(ray)
    parallax = np.linalg.norm(current - before, axis=1)
    sig = (
        np.abs(d)
        * prior_m
        / C.baseline_m
        * np.linalg.norm(ray, axis=1)
        / (ray[:, 2] ** 2)
    )
    valid = (ray[:, 2] > 0.5) & (sig <= 0.45) & (parallax <= 8.0) & (d >= -0.75)
    ids = np.array(
        [i for i in np.flatnonzero(valid) if reciprocal(a, *p[i], d[i])], int
    )
    diagnostics = dict(
        corners=len(points),
        signed=len(seeds),
        eligible=int(valid.sum()),
        seeds=len(ids),
        columns=columns(p[ids]),
        subpixel=int((d[ids] < 1).sum()),
        low=int((d[ids] < 2).sum()),
        middle=int((d[ids] < 4).sum()),
    )
    kept = []
    if len(ids):
        tracked, ok = flow(a.left, b.left, p[ids], current[ids])
        for j in np.flatnonzero(ok):
            i = ids[j]
            q = tracked[j]
            if consistency(a.left, b.left, p[i], q) < 0.7:
                continue
            check = correlation(b.left, b.right, *q)
            if (
                check is None
                or abs(check[0] - d[i] / ray[i, 2]) > 0.65
                or not reciprocal(b, *q, check[0])
            ):
                continue
            kept.append([*p[i], d[i], *q, check[0], sig[i], parallax[i]])
    values = np.asarray(kept, float).reshape(-1, 8)
    result = Tracks(values[:, :2], values[:, 2], values[:, 3:5], values[:, 5])
    diagnostics.update(
        tracked=len(result),
        spread=columns(result.anchor),
        width=float(np.ptp(result.anchor[:, 0])) if len(result) else 0.0,
        height=float(np.ptp(result.anchor[:, 1])) if len(result) else 0.0,
        near_zero=int((result.disparity < 1).sum()),
        below_two=int((result.disparity < 2).sum()),
        strict=int(((values[:, 6] <= 0.25) & (values[:, 7] <= 3)).sum()),
        top=int((result.anchor[:, 1] < 160).sum()),
    )
    return result, diagnostics
