"""Causal readouts for a sliding stereo window. No absolute measurements."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import numpy as np
from .. import motion as M
from . import bundle


@dataclass(frozen=True)
class Step:
    relative: np.ndarray | None
    rolling: np.ndarray | None
    reason: str
    poses: int
    landmarks: int
    long_tracks: int
    iterations: int
    before: float
    after: float


def bounded(pose, prior):
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise M.Lost("invalid_increment")
    rot = pose[:3, :3]
    change = rot.T @ prior[:3, :3]
    if (
        np.linalg.norm(pose[:3, 3] - prior[:3, 3]) > 0.08
        or np.linalg.norm(pose[:3, 3]) > 1.5
        or not np.allclose(rot.T @ rot, np.eye(3), rtol=0, atol=1.0e-6)
        or np.linalg.det(rot) < 0.999999
        or np.trace(rot) < 1 + 2 * math.cos(0.6)
        or np.trace(change) < 1 + 2 * math.cos(0.03)
    ):
        raise M.Lost("window_departure")


class Tracker:
    """Read from adjacent stereo results. Reset on rejection or failed refinement."""

    def __init__(self, cam, width=4, ratio=1.0, iterations=6, *, solver=bundle.solve):
        if type(width) is not int or not 1 <= width <= 6:
            raise ValueError("invalid camera window")
        self.cam = cam
        self.width = width
        self.ratio = ratio
        self.iterations = iterations
        self._solve = solver
        self._failed = False
        self._last = None
        self._clear()

    def _clear(self):
        self._history = deque(maxlen=self.width)
        self._origin = np.eye(4)
        self._previous = np.eye(4)

    def update(self, pair):
        if self._failed:
            raise ValueError("aborted window")
        self._failed = True
        if (
            (self._last is not None and pair.index != self._last + 1)
            or pair.duration <= 0
            or (pair.pose is not None and pair.duration > 3000000)
        ):
            raise ValueError("camera sequence broken")
        self._last = pair.index
        if pair.pose is None:
            self._clear()
            self._failed = False
            return Step(None, None, pair.status["reason"], 0, 0, 0, 0, 0.0, 0.0)
        self._history.append(pair)
        try:
            result = self._solve(
                self.cam,
                tuple(self._history),
                ratio=self.ratio,
                iterations=self.iterations,
            )
            q = result.camera_from_first
            # Camera-to-first for the current pose, then back to the previous
            # frame, once using the fit and once using the previous published pose.
            now = M.invert(q[-1])
            relative = q[-2] @ now
            position = self._origin @ now
            rolling = M.invert(self._previous) @ position
            bounded(relative, pair.pose)
            bounded(rolling, pair.pose)
            if len(self._history) == self.width:
                self._origin = self._origin @ M.invert(q[1])
            self._previous = position
        except M.Lost as why:
            self._clear()
            self._failed = False
            return Step(
                pair.pose.copy(), pair.pose.copy(), str(why), 0, 0, 0, 0, 0.0, 0.0
            )
        self._failed = False
        return Step(
            relative,
            rolling,
            "",
            len(q),
            result.support,
            result.long,
            result.iterations,
            result.median_before,
            result.median_after,
        )
