"""Fuse a short, settled sequence of registered stereo measurements.

Each pixel must be observed at least three times. No spatial filling, image
warping or object labels. Valid only for the synthetic stationary fixture.
"""

from __future__ import annotations

from dataclasses import dataclass
import cv2 as cv
import numpy as np

from rover_replay.clock import Stamp
from rover_replay.records import identifier, natural
from .scene import View, N


@dataclass(frozen=True)
class Exposure:
    stamp: Stamp
    sequence: int
    calibration: str
    stationary: bool
    image: View


def fuse(
    frames: tuple[Exposure, ...], now_ms: int, epoch: int, calibration: str
) -> View:
    if not 3 <= len(frames) <= 9:
        raise ValueError("burst_length")
    identifier(calibration)
    last = frames[-1].image
    previous = None
    for item in reversed(frames):
        natural(item.sequence, 1)
        v = item.image
        if (
            item.calibration != calibration
            or item.stationary is not True
            or v.focal != last.focal
            or not 100 <= v.focal <= 300
        ):
            raise ValueError("rig_changed")
        if (
            v.rgb.shape != (N, N, 3)
            or v.rgb.dtype != np.uint8
            or v.depth.shape != (N, N)
            or v.depth.dtype != np.float32
        ):
            raise ValueError("image_format")
        if item.stamp.age(now_ms, epoch) >= (200 if previous else 50):
            raise ValueError("stale_capture")
        if previous:
            if (
                previous.sequence != item.sequence + 1
                or not 10 <= previous.stamp.ms - item.stamp.ms <= 40
            ):
                raise ValueError("capture_order")
            difference = cv.absdiff(v.rgb, last.rgb)
            if cv.blur(difference, (9, 9)).max() > 13:
                raise ValueError("scene_changed")
        previous = item
    z = np.stack([f.image.depth for f in frames])
    good = np.isfinite(z) & (z > 0.2) & (z < 3.0)
    count = good.sum(axis=0, dtype=np.uint8)
    # Work in inverse range, proportional to disparity for a fixed stereo rig.
    inv = np.zeros_like(z)
    np.divide(1.0, z, where=good, out=inv)
    # Sorted zeros at the bottom represent missing returns. Select the lower
    # median of the surviving values and trim large residuals before averaging.
    ordered = np.sort(inv, axis=0)
    median = np.take_along_axis(ordered, (len(frames) - 1 - count // 2)[None], axis=0)
    supported = good & (np.abs(inv - median) <= 0.065)
    count = supported.sum(axis=0, dtype=np.uint8)
    total = inv.sum(axis=0, where=supported)
    valid = (count >= max(3, (len(frames) + 1) // 2)) & np.any(supported[-2:], axis=0)
    fused = np.full((N, N), np.nan, np.float32)
    np.divide(count, total, out=fused, where=valid)
    return View(last.rgb, fused, last.focal)
