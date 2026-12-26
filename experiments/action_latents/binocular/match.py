"""Compute depth exclusively from rectified images in the original pixel units."""

from __future__ import annotations
import cv2 as cv
import numpy as np
from terrain_forecast import sensor
from stereo_quality import matcher
from stereo_quality.data import Stereo, Images
from .lens import K, SIZE

RECTIFIED = Stereo(K.width, K.height, K.fx, K.cx, K.cy, 0.0, sensor.BASELINE, 128)


def gray(x):
    if not isinstance(x, np.ndarray) or x.shape != (*SIZE, 3) or x.dtype != np.uint8:
        raise ValueError("expected a full resolution RGB exposure")
    return cv.cvtColor(x, cv.COLOR_RGB2GRAY)


def estimate(left, right, method="three", normalize="raw", limit=1.0):
    if method not in ("three", "sgbm", "bm") or not 0.1 <= limit <= 2.0:
        raise ValueError("stereo settings")
    pair = matcher.prepare(Images(RECTIFIED, gray(left), gray(right)), normalize)
    m = matcher.match(pair, method, cap=128, reciprocal=True)
    aligned = (slice(1, None, 2), slice(1, None, 2))
    pixels = m.disparity[aligned]
    accepted = m.valid[aligned] & (m.error[aligned] <= limit)
    d = pixels * sensor.MULTIPLIER
    lo, hi = sensor.SCALE / 5.5, sensor.SCALE / 0.24
    ok = accepted & (d >= lo) & (d <= hi)
    return np.where(ok, np.rint(d), 0).astype("<u2")
