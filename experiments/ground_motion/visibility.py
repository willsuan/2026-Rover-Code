"""Check distributed image contrast before reading stationary plane discrepancies."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
from stereo_quality.data import Images
from . import rig_check as rig


@dataclass(frozen=True)
class Support:
    active: int
    rows: int
    columns: int
    median: float
    informative: bool


def strength(pixels):
    # Suppress uncorrelated fine noise and slowly varying lens shading. The
    # two views are tested in the same coarse regions, without assuming a match.
    q = pixels.astype("f4")
    low = cv2.GaussianBlur(q, (7, 7), 1.25)
    high = cv2.GaussianBlur(q, (21, 21), 4.0)
    d = (low - high)[rig.ROWS, rig.COLS].ravel().astype(float)
    idx = rig.grid()[3]
    mean = np.bincount(idx, d) / 96
    var = np.bincount(idx, d * d) / 96 - mean**2
    return np.sqrt(np.maximum(0.0, var)).reshape(7, 13)


def inspect(image):
    if type(image) is not Images or image.camera != rig.profile.load()[1].calibration:
        raise ValueError("wrong support profile")
    observed = np.minimum(strength(image.left), strength(image.right))
    strong = observed > 2.0
    total = int(strong.sum())
    rows = int((strong.sum(axis=1) >= 3).sum())
    columns = int((strong.sum(axis=0) >= 2).sum())
    return Support(
        total,
        rows,
        columns,
        float(np.median(observed)),
        total >= 24 and rows >= 4 and columns >= 6,
    )
