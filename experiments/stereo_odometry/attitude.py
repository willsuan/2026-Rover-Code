"""Offline lagged corrections from independent gravity and sun directions.

Each output is available at the second image, after the previous interval's
measurements have arrived. Only rotation changes. Never ingest a position fix.
"""

from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np


def exp(vector):
    return cv.Rodrigues(np.asarray(vector, dtype=np.float64))[0]


def log(rotation):
    return cv.Rodrigues(np.asarray(rotation, dtype=np.float64))[0].ravel()


def unit(u):
    norm = np.linalg.norm(u)
    if not np.isfinite(norm) or norm < 1e-10:
        raise ValueError("bad_direction")
    return u / norm


@dataclass(frozen=True)
class Reading:
    time_us: int
    source: str
    camera_vector: tuple[float, float, float]

    def __post_init__(self):
        if (
            type(self.time_us) is not int
            or self.time_us < 0
            or self.source not in ("sun", "tilt")
            or len(self.camera_vector) != 3
            or not abs(np.linalg.norm(self.camera_vector) - 1.0) < 1e-6
        ):
            raise ValueError("attitude_reading")


def sun_at(anchor, seconds, latitude):
    # Short-interval approximation, tracking the mean solar day only.
    axis = np.array([0.0, math.cos(latitude), math.sin(latitude)])
    return exp(-2.0 * math.pi / 86400.0 * seconds * axis) @ anchor


class Attitude:
    def __init__(self, time_us, initial, latitude, *, tilt_gain=0.075, sun_gain=0.0):
        if not (
            math.isfinite(latitude)
            and abs(latitude) <= math.pi / 2
            and 0.0 < tilt_gain <= 0.5
            and 0.0 <= sun_gain <= 0.5
        ):
            raise ValueError("attitude_options")
        if (
            initial.shape != (3, 3)
            or not np.allclose(initial.T @ initial, np.eye(3), atol=1e-6)
            or np.linalg.det(initial) < 0.99999
        ):
            raise ValueError("initial_rotation")
        self.rotation = initial.copy()
        self.previous = time_us
        self.start = time_us
        self.latitude = latitude
        self.tilt_gain = tilt_gain
        self.sun_gain = sun_gain
        self.reference = None
        self.counts = Counter()
        self.innovations = []
        self.seen = {"tilt": -1, "sun": -1}

    def step(self, time_us, increment, events):
        if time_us <= self.previous or time_us - self.previous > 3_000_000:
            raise ValueError("attitude_interval")
        if (
            increment.shape != (4, 4)
            or not np.isfinite(increment).all()
            or not np.allclose(
                increment[:3, :3].T @ increment[:3, :3], np.eye(3), atol=1e-5
            )
            or np.linalg.det(increment[:3, :3]) < 0.99999
        ):
            raise ValueError("attitude_increment")
        # Reject invalid ordering before mutating the filter.
        last = self.seen.copy()
        for e in events:
            if e.time_us > time_us or e.time_us <= last[e.source]:
                raise ValueError("attitude_order")
            last[e.source] = e.time_us
        if any(a.time_us > b.time_us for a, b in zip(events, events[1:])):
            raise ValueError("attitude_order")
        self.seen = last
        angle = log(increment[:3, :3])
        dt = time_us - self.previous
        correction = np.eye(3)
        for sample in events:
            source = sample.source
            age = sample.time_us - self.previous
            if age < 0 and (
                self.previous != self.start or source != "sun" or age < -2_000_000
            ):
                self.counts["too_old"] += 1
                continue
            if source == "sun" and not self.sun_gain:
                continue
            fraction = max(0.0, age / dt)
            at = correction @ self.rotation @ exp(angle * fraction)
            vector = at @ np.asarray(sample.camera_vector)
            if source == "tilt":
                delta = np.cross(vector, [0.0, 0.0, -1.0])
                gain = self.tilt_gain
                agree = -vector[2]
            else:
                if self.reference is None:
                    if sample.time_us - self.start > 2_000_000:
                        self.counts["no_initial_sun"] += 1
                        continue
                    self.reference = (sample.time_us, vector)
                    self.counts["anchor"] += 1
                    continue
                t0, anchor = self.reference
                target = sun_at(anchor, (sample.time_us - t0) * 1.0e-6, self.latitude)
                # Horizontal heading only. No inferred pitch from the sun.
                if min(np.linalg.norm(vector[:2]), np.linalg.norm(target[:2])) < 0.3:
                    self.counts["near_zenith"] += 1
                    continue
                a, b = unit(vector[:2]), unit(target[:2])
                delta = np.array([0.0, 0.0, a[0] * b[1] - a[1] * b[0]])
                gain = self.sun_gain
                agree = float(a @ b)
            norm = float(np.linalg.norm(delta))
            if agree < math.cos(0.35):
                self.counts["outlier_" + source] += 1
                continue
            # Limit the influence of vibration and uncertain sample timing.
            step = gain * min(1.0, 0.06 / max(1.0e-10, norm)) * delta
            correction = exp(step) @ correction
            self.counts[source] += 1
            self.innovations.append((source, sample.time_us, math.atan2(norm, agree)))
        result = increment.copy()
        current = correction @ self.rotation @ increment[:3, :3]
        result[:3, :3] = self.rotation.T @ current
        self.rotation = current
        self.previous = time_us
        return result
