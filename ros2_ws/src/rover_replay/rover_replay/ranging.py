"""Complete planar range scans with explicit unknowns for the virtual scene."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .clock import Stamp
from .geometry import Footprint, Pose
from .guard import Coverage

ANGLES = np.arange(180, dtype=float) * (math.tau / 180)
X = np.cos(ANGLES)
Y = np.sin(ANGLES)


@dataclass(frozen=True, slots=True)
class Scan:
    stamp: Stamp
    metres: np.ndarray


def coverage(scan: Scan, body: Footprint, speed: float, turn: float) -> Coverage:
    """Approximate clearance for simulated obstacles wider than the ray spacing."""
    d = scan.metres
    if (
        d.shape != X.shape
        or not np.isfinite(d).all()
        or np.min(d) <= 0
        or np.max(d) > 8.0
    ):
        raise ValueError("unknown_space")
    x = d * X
    corridor = np.abs(d * Y) <= body.half_width + 0.13
    front = x[corridor & (x > 0)]
    rear = -x[corridor & (x < 0)]
    if not len(front) or not len(rear):
        raise ValueError("incomplete_scan")
    return Coverage(
        scan.stamp,
        float(np.min(front)) - body.front - 0.035,
        float(np.min(rear)) - body.rear - 0.035,
        float(np.min(d)) - body.radius - 0.035,
        speed,
        turn,
    )


def range_witness(scan: Scan, target_local: tuple[float, float]) -> bool:
    """Require a separate return in the expected target sector at rest."""
    x, y = target_local
    distance = math.hypot(x, y)
    if not 0.0 < distance <= 3.0 or x <= 0:
        return False
    inside = X * x + Y * y >= distance * math.cos(math.radians(3))
    returns = scan.metres[inside]
    return bool(
        len(returns) >= 2
        and np.isfinite(returns).all()
        and np.max(np.abs(returns - (distance - 0.115))) <= 0.085
    )


def simulate_scan(
    pose: Pose, circles: tuple[tuple[float, float, float], ...], stamp: Stamp, rng
) -> Scan:
    # Nearest intersection of each ray with a set of cylinders. A clear
    # ray to 8 m has a valid finite return. NaN denotes unobserved space.
    d = np.full(len(X), 8.0)
    for x, y, r in circles:
        a, b = pose.local(x, y)
        if a * a + b * b > (8.0 + r) ** 2:
            continue
        proj = a * X + b * Y
        disc = r * r - (a * Y - b * X) ** 2
        mask = (disc >= 0) & (proj > 0)
        d[mask] = np.minimum(d[mask], proj[mask] - np.sqrt(disc[mask]))
    d = np.minimum(8.0, d + rng.normal(0.0, 0.002, len(d)))
    return Scan(stamp, d)
