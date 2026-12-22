"""Two-marker practice sign on a designated fixture, without human tracking."""

from __future__ import annotations
from dataclasses import dataclass
import math
import cv2 as cv
import numpy as np

from .clock import Stamp
from .records import identifier, natural
from .suit import Signal

SIZE = (640, 360)
LEFT = 34
RIGHT = 37


@dataclass(frozen=True, slots=True)
class Image:
    data: np.ndarray
    stamp: Stamp
    seq: int
    frame: str = "sign-optical"


def matches(data):
    if data.dtype != np.uint8 or data.shape != SIZE[::-1]:
        return False
    dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    if hasattr(cv.aruco, "ArucoDetector"):
        corners, labels, _ = cv.aruco.ArucoDetector(dictionary).detectMarkers(data)
    else:
        corners, labels, _ = cv.aruco.detectMarkers(data, dictionary)
    if (
        labels is None
        or len(labels) != 2
        or set(map(int, labels.reshape(-1))) != {LEFT, RIGHT}
    ):
        return False
    polygons = {int(k): p.reshape(4, 2) for k, p in zip(labels.reshape(-1), corners)}
    a, b = polygons[LEFT], polygons[RIGHT]
    widths = []
    for p in (a, b):
        sides = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        if (
            min(sides) < 18
            or max(sides) > 1.24 * min(sides)
            or p[1, 0] < p[0, 0] + 0.82 * max(sides)
            or p[3, 1] < p[0, 1] + 0.82 * max(sides)
        ):
            return False
        widths.append(float(np.mean(sides)))
    dx, dy = (b.mean(0) - a.mean(0)) / np.mean(widths)
    return bool(
        min(widths) > 0.86 * max(widths) and 1.48 < dx < 2.18 and abs(dy) < 0.34
    )


class SignReader:
    def __init__(self, episode, subject, epoch):
        self.episode = identifier(episode)
        self.subject = identifier(subject)
        self.epoch = natural(epoch, 1)
        self.last = None
        self.streak = 0
        self.sent = False

    def observe(self, now, x: Image):
        if self.sent:
            return None
        try:
            valid = (
                isinstance(x, Image)
                and x.frame == "sign-optical"
                and isinstance(x.data, np.ndarray)
                and isinstance(x.stamp, Stamp)
                and natural(x.seq, 1) > 0
                and x.stamp.age(now, self.epoch) < 80
            )
        except (TypeError, ValueError):
            valid = False
        if not valid:
            self.streak = 0
            return None
        if self.last:
            seq, stamp = self.last
            if natural(x.seq, 1) <= seq or x.stamp.ms <= stamp:
                self.streak = 0
                return None
            if x.seq != seq + 1 or not 20 <= x.stamp.ms - stamp <= 80:
                self.streak = 0
        self.last = natural(x.seq, 1), x.stamp.ms
        self.streak = self.streak + 1 if matches(x.data) else 0
        if self.streak < 3:
            return None
        self.sent = True
        return Signal(
            x.stamp, 1, self.subject, "follow", "sign", self.episode, self.streak
        )


def render(seed, ms, seq, range_m, *, variant="nominal"):
    """Synthetic camera. Marker IDs and geometry are arbitrary test fixtures."""
    if not math.isfinite(range_m) or not 0.8 <= range_m <= 30:
        raise ValueError("fixture_range")
    rng = np.random.default_rng(seed + seq * 2089)
    d = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    tags = {
        "nominal": [LEFT, RIGHT],
        "other": [33, RIGHT],
        "reversed": [RIGHT, LEFT],
        "missing": [LEFT],
        "extra": [LEFT, RIGHT, 35],
        "empty": [],
    }[variant]
    canvas = np.full((360, 640), 200, np.uint8)
    diameter = round(920 * 0.09 / range_m)
    if diameter >= 6:
        for i, tag in enumerate(tags):
            x = round(320 + 920 * 0.16 * (i - 0.5) / range_m - diameter / 2)
            y = round(180 - diameter / 2)
            code = (
                cv.aruco.generateImageMarker(d, tag, diameter)
                if hasattr(cv.aruco, "generateImageMarker")
                else cv.aruco.drawMarker(d, tag, diameter)
            )
            canvas[y : y + diameter, x : x + diameter] = code
    warp = cv.getRotationMatrix2D(
        (320, 180), float(rng.uniform(-6.0, 6.0)), float(rng.uniform(0.96, 1.03))
    )
    warp[:, 2] += rng.uniform(-3.0, 3.0, 2)
    data = cv.warpAffine(canvas, warp, SIZE, borderValue=200)
    data = cv.GaussianBlur(data, (3, 3), 0.45)
    data = np.clip(
        data.astype(float) * rng.uniform(0.68, 1.07) + rng.normal(0.0, 2.0, data.shape),
        0,
        255,
    ).astype(np.uint8)
    return Image(data, Stamp(1, ms - 6, 1), seq)
