"""Choose a landing point in the surveyed, otherwise empty receiving area.

Our only unknown solids here are stationary blocks on the visible source
table. Separate camera coverage is required for a real receiving area.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .clearance import cloud


@dataclass(frozen=True)
class Landing:
    allowed: bool
    offset_m: tuple[float, float]
    obstacles: int
    tested: int


def background(points, pick):
    """Exclude only the modeled tool near its observed starting pose."""
    center = pick.anchor.point
    angle = pick.chosen.angle
    c, s = math.cos(angle), math.sin(angle)
    # Retain point evidence of obstacles above the support. Isolated
    # high pixels on a noisy stereo background need local corroboration.
    elevated = points[points[:, 2] > 0.010]
    xy = elevated[:, :2] + (0.500, 0.083)
    x, y = xy[:, 0] - center[0], xy[:, 1] - center[1]
    a, b = c * x + s * y, c * y - s * x
    grip = (np.abs(a) < 0.120) & (np.abs(b) < 0.020) & (elevated[:, 2] < 0.046)
    stem = (a > 0.080) & (a < 0.194) & (np.abs(b) < 0.019) & (elevated[:, 2] < 0.038)
    head = (a > 0.120) & (a < 0.277) & (np.abs(b) < 0.122) & (elevated[:, 2] < 0.046)
    free = xy[~(grip | stem | head)]
    if len(free) < 3:
        return free[:0]
    # A 9 mm square at table height spans about two or three image pixels.
    uv = np.floor(free / 0.009).astype(np.int64)
    codes = uv[:, 0] * 4096 + uv[:, 1]
    _, inverse, n = np.unique(codes, return_inverse=True, return_counts=True)
    return free[n[inverse.reshape(-1)] >= 3]


def search(points, pick, destination):
    obs = background(points, pick)
    if not len(obs):
        return Landing(True, (0.0, 0.0), 0, 1)
    c, s = math.cos(pick.chosen.angle), math.sin(pick.chosen.angle)
    x, y = obs[:, 0] - destination[0], obs[:, 1] - destination[1]
    a, b = c * x + s * y, c * y - s * x
    dx, dy = np.subtract(pick.chosen.point[:2], pick.anchor.point[:2])
    # The jaw center can be offset from the handle center.
    along = c * dx + s * dy
    across = c * dy - s * dx
    candidates = [(0.0, 0.0)] + [
        (r * math.cos(t), r * math.sin(t))
        for r in (0.012, 0.020)
        for t in np.arange(16) * math.pi / 8
    ]
    count = 0
    for u, v in candidates:
        if math.hypot(dx + u, dy + v) > 0.039:
            continue
        count += 1
        w = a - (c * u + s * v)
        h = b - (c * v - s * u)
        # Hypothetical tool envelope enlarged for angular, registration,
        # gripping and placement error. Include the two pads and palm.
        handle = (np.abs(w) <= 0.114) & (np.abs(h) <= 0.036)
        stem = (np.abs(w - 0.134) <= 0.060) & (np.abs(h) <= 0.032)
        head = (np.abs(w - 0.197) <= 0.054) & (np.abs(h + 0.012) <= 0.114)
        gripper = (np.abs(w - along) <= 0.043) & (np.abs(h - across) <= 0.067)
        if not np.any(handle | stem | head | gripper):
            return Landing(True, (u, v), len(obs), count)
    return Landing(False, (0.0, 0.0), len(obs), count)


def plan(pair, pick, destination):
    return search(cloud(pair), pick, destination)
