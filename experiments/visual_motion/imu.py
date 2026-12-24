"""Integrate an acquired body gyro, separate from the scene and translation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import cv2
import numpy as np

from rover_dynamics.scores import wrapped

DT = 0.02
BLOCK = 5


def level(up):
    """Horizontal frame aligned with the current forward axis."""
    g = np.asarray(up, dtype=float)
    if g.shape != (3,) or not 0.80 <= np.linalg.norm(g) <= 1.20 or g[2] < 0.55:
        raise ValueError("uncertain gravity direction")
    z = g / np.linalg.norm(g)
    y = np.array([0.0, z[2], -z[1]])
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.vstack((x, y, z))


def yaw(R):
    return math.atan2(R[1, 0], R[0, 0])


@dataclass(frozen=True)
class Interval:
    previous_from_current: np.ndarray
    horizontal_from_previous: np.ndarray
    angle: float

    def __post_init__(self):
        for m in (self.previous_from_current, self.horizontal_from_previous):
            if (
                m.shape != (3, 3)
                or not np.allclose(m.T @ m, np.eye(3), atol=1.0e-7, rtol=0.0)
                or np.linalg.det(m) < 0.9999
            ):
                raise ValueError("invalid gyro rotation")
        if not np.isfinite(self.angle) or abs(self.angle) > 1:
            raise ValueError("excessive angle")

    def velocity(self, translation):
        """Planar mean velocity in the horizontal frame at mid yaw."""
        x, y, _ = self.horizontal_from_previous @ translation
        c, s = math.cos(self.angle / 2), math.sin(self.angle / 2)
        return np.array([c * x + s * y, c * y - s * x]) / (BLOCK * DT)


class Attitude:
    def __init__(self, rest_up):
        self._rotation = level(rest_up)
        self._prior = None

    def advance(self, calibrated_rates):
        rates = calibrated_rates
        if (
            not isinstance(rates, np.ndarray)
            or rates.shape != (BLOCK + 1, 3)
            or rates.dtype.kind != "f"
            or not np.isfinite(rates).all()
            or np.max(abs(rates)) > 20
            or (self._prior is not None and not np.array_equal(rates[0], self._prior))
        ):
            raise ValueError("incomplete or interrupted inertial interval")
        previous = self._rotation
        relative = np.eye(3)
        for q in 0.5 * DT * (rates[:-1].astype(float) + rates[1:]):
            relative = relative @ cv2.Rodrigues(q)[0]
        current = previous @ relative
        if current[2, 2] < 0.55:
            raise ValueError("outside planar frame")
        result = Interval(
            relative, level(previous[2]), float(wrapped(yaw(current) - yaw(previous)))
        )
        self._rotation = current
        self._prior = rates[-1].copy()
        return result
