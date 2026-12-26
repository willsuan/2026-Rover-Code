"""One conditioned stereo pair per clock tick, followed by unmodified Trails."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from precision_motion.exposure import optics
from stereo_quality.data import Images

from ..devon import CAMERA
from ..trails import record

METHODS = ("raw", "uniform", "clahe", "local", "switch", "adaptive")
AVAILABLE = {
    "raw": ("original",),
    "uniform": ("uniform",),
    "clahe": ("clahe",),
    "local": ("local",),
    "switch": ("original", "clahe"),
    "adaptive": ("original", "local", "detail"),
}


@dataclass(frozen=True)
class Lens:
    mean: float
    deviation: float
    clipped: float


def inspect(raw):
    # The centre band avoids a large part of the bright sky. Both the
    # camera identity and this crop are specific to the cart rig.
    region = raw[144:320]
    mean, deviation = cv2.meanStdDev(region)
    clipped = cv2.countNonZero(cv2.inRange(region, 252, 255)) / region.size
    return Lens(mean.item(), deviation.item(), clipped)


def select(a, b):
    # Use the same representation in both eyes. A severe exposure
    # mismatch and a shared washout call for different responses.
    if abs(a.mean - b.mean) > 31:
        return "local"
    if (
        max(a.clipped, b.clipped) < 0.006
        and min(a.deviation, b.deviation) < 22
        and max(a.mean, b.mean) > 155
    ):
        return "detail"
    return "original"


def detail(raw):
    intensity = raw.astype("f4")
    boosted = intensity + 0.4 * (intensity - smooth(intensity))
    return np.clip(np.rint(boosted), 0, 255).astype("u1")


def smooth(field):
    # Approximate a 24 px blur for the illumination and energy fields
    # only. The matcher still sees detail at the original pixel centres.
    grid = cv2.resize(field, (64, 48), interpolation=cv2.INTER_AREA)
    grid = cv2.GaussianBlur(grid, (0, 0), 3)
    return cv2.resize(grid, (512, 384), interpolation=cv2.INTER_LINEAR)


def local(raw):
    intensity = raw.astype("f4")
    detail = intensity - smooth(intensity)
    contrast = np.sqrt(smooth(detail * detail) + 4)
    gain = np.clip(30 / contrast, 1, 10)
    return np.clip(np.rint(125 + detail * gain), 0, 255).astype("u1")


class Conditioner:
    def __init__(self, mode):
        if mode not in METHODS:
            raise ValueError("unknown photometric method")
        self.mode = mode
        if mode in ("clahe", "switch"):
            self.clahe = cv2.createCLAHE(2, (8, 6))

    def prepare(self, pair):
        if pair is None:
            return None, "absent"
        if (
            type(pair) is not Images
            or pair.camera != CAMERA
            or any(
                type(frame) is not np.ndarray
                or frame.dtype != np.uint8
                or frame.shape != CAMERA.shape
                for frame in (pair.left, pair.right)
            )
        ):
            raise ValueError("wrong recorded stereo input")
        # A delivered blank is distinguishable from a missing pair.
        for frame in (pair.left, pair.right):
            a, b = cv2.minMaxLoc(frame)[:2]
            if b - a < 2:
                return None, "unusable"
        treatment = self.mode
        if treatment == "raw":
            return pair, "original"
        if treatment == "uniform":
            return optics.normalize(pair, weighted=True), "uniform"
        if treatment in ("adaptive", "switch"):
            treatment = select(inspect(pair.left), inspect(pair.right))
            if treatment == "original":
                return pair, "original"
            if self.mode == "switch":
                treatment = "clahe"
        if treatment == "clahe":
            transform = self.clahe.apply
        else:
            transform = local if treatment == "local" else detail
        return Images(CAMERA, transform(pair.left), transform(pair.right)), treatment


class Reader:
    """The transfer stream has only camera observations and their clocks."""

    def __init__(self, mode):
        self.conditioner = Conditioner(mode)
        self.trails = record.reader(CAMERA, "reduced")
        self.last = 0
        self.failed = False

    def update(self, index, stamp_ns, pair):
        if self.failed:
            raise ValueError("aborted stereo transfer")
        self.failed = True
        if type(stamp_ns) is not int or not self.last < stamp_ns < 2**63:
            raise ValueError("invalid transfer clock")
        self.last = stamp_ns
        prepared, state = self.conditioner.prepare(pair)
        if prepared is None:
            result = self.trails.update(index, loss=state)
        else:
            result = self.trails.update(index, stamp_ns, prepared)
        self.failed = False
        return result, state
