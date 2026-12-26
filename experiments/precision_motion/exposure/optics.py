"""Pixel-only exposure checks and bounded local contrast normalization."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum

import cv2
import numpy as np

from rover_replay.records import natural
from stereo_quality.data import Images
from visual_motion import profile


class State(IntEnum):
    BETWEEN = 0
    ABSENT = 1
    UNUSABLE = 2
    NOMINAL = 3
    DEGRADED = 4


@dataclass(frozen=True)
class Evidence:
    state: State
    clipped: float = 0.0
    extreme: float = 0.0

    @property
    def suspect(self):
        return self.state in (State.UNUSABLE, State.DEGRADED)


def inspect(index, pair):
    """Only current pixels enter. Neither missing data nor odd slots are dark frames."""
    natural(index, 0, 50)
    if index % 2:
        if pair is not None:
            raise ValueError("unscheduled exposure")
        return Evidence(State.BETWEEN)
    if pair is None:
        return Evidence(State.ABSENT)
    cam = profile.load()[1].calibration
    if (
        type(pair) is not Images
        or pair.camera != cam
        or any(
            type(raw) is not np.ndarray
            or raw.shape != cam.shape
            or raw.dtype != np.uint8
            for raw in (pair.left, pair.right)
        )
    ):
        raise ValueError("invalid calibrated stereo exposure")

    # Restrict diagnostics to the projected ground region. Small cells
    # expose veiling without requiring any pixels to have hit a rail.
    lens = []
    bad = False
    for raw in (pair.left, pair.right):
        roi = raw[16:80]
        _, std = cv2.meanStdDev(roi)
        local = cv2.resize(roi, (12, 4), interpolation=cv2.INTER_AREA)
        clipped = float(np.mean((roi >= 252) | (roi <= 3)))
        extreme = float(np.mean((local < 67) | (local > 165)))
        lens.append((clipped, extreme))
        bad |= bool(std[0, 0] < 2 or clipped > 0.985)
    clips, extremes = zip(*lens)
    clip, extreme = max(clips), max(extremes)
    if bad:
        return Evidence(State.UNUSABLE, clip, extreme)
    suspect = clip > 0.004 or extreme >= 0.05
    return Evidence(State.DEGRADED if suspect else State.NOMINAL, clip, extreme)


def local(raw, *, weighted):
    """Dampen spatial offsets and multiplicative flicker on a single lens."""
    a = raw.astype("f4")
    mean = cv2.GaussianBlur(a, (0, 0), 3.0)
    high = a - mean
    energy = cv2.GaussianBlur(high * high, (0, 0), 3.0)
    # The unweighted comparison keeps its original 8-count noise floor.
    # The selected 3-count floor preserves more detail under a bright veil.
    level, floor = (15.0, 3.0) if weighted else (16.0, 8.0)
    detail = level * high / np.sqrt(floor * floor + energy)
    if weighted:
        # Give a moving dark mask little leverage, including its boundary.
        # A locally constant output adds no contrast to the broad search.
        scale = np.clip((cv2.erode(mean, np.ones((7, 7), "u1")) - 53) / 32, 0, 1)
        detail *= scale
    return np.rint(125 + detail).clip(0, 255).astype("u1")


def normalize(pair, *, weighted):
    if pair is None:
        return None
    return replace(
        pair,
        left=local(pair.left, weighted=weighted),
        right=local(pair.right, weighted=weighted),
    )


def prepare(index, pair):
    state = inspect(index, pair)
    if state.state == State.UNUSABLE:
        return None, state
    if state.state == State.DEGRADED:
        return normalize(pair, weighted=True), state
    return pair, state


def uniform(index, pair):
    """The stronger control keeps the same blank rejection and normalizes every pair."""
    if inspect(index, pair).state == State.UNUSABLE:
        return None
    return normalize(pair, weighted=True)


def search(pair, evidence):
    """Compensate for reduced visible area only in the broad search."""
    if pair is None or evidence.clipped < 0.05:
        return pair
    # The correlation support grid includes flat, clipped regions. Increase
    # contrast in proportion to inverse remaining area, capped at 2.5x.
    gain = 1 / max(0.40, 1 - evidence.clipped)

    def amplify(a):
        return np.rint(125 + (a.astype("f4") - 125) * gain).clip(0, 255).astype("u1")

    return replace(pair, left=amplify(pair.left), right=amplify(pair.right))
