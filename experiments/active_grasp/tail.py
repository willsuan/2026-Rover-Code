"""Sub-pixel axial change points in two calibrated, measured shaft profiles.

The estimate is for balance and release. It can never replace the observed
pickup pixel, establish object identity or add a measurement to a sweep.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from grip_depth.proposal import D
from low_obstacles.geometry import Basis
from near_surface.measure import inputs
from . import rays

# Coordinate relative to the selected anchor, positive toward the head.
GRID = np.arange(-296, -115, dtype=np.float64) * 0.0005
METHODS = ("anchor", "direct", "learned")


def transition(along, height):
    """Soft change point from the support plane to the nominal handle top.

    The cost of a split is wrong-side occupancy on directly supported rays.
    Prefix sums avoid a full cost matrix. The width of this soft minimum
    rejects ambiguous estimates, without interpreting it as a probability.
    """
    if (
        along.shape != height.shape
        or along.ndim != 1
        or not np.isfinite([along, height]).all()
    ):
        raise ValueError("malformed profile")
    if len(height) < 40:
        return None
    order = np.argsort(along)
    x = along[order]
    h = height[order]
    raised = np.clip((h - 0.018) / 0.011, 0, 1) * np.clip((0.051 - h) / 0.011, 0, 1)
    # Moving an observation to the left of a proposed end replaces
    # (1 - raised) by raised. The constant base cost cancels.
    idx = np.searchsorted(x, GRID)
    cost = np.r_[0.0, np.cumsum(2 * raised - 1.0, dtype=np.float64)][idx]
    w = np.exp(-0.5 * (cost - cost.min()))
    w /= w.sum()
    estimate = float(w @ GRID)
    if float(w @ np.square(GRID - estimate)) > 0.004**2:
        return None
    before = (x >= estimate - 0.018) & (x < estimate)
    after = (x >= estimate) & (x <= estimate + 0.018)
    if (
        min(before.sum(), after.sum()) < 8
        or raised[after].mean() - raised[before].mean() < 0.53
    ):
        return None
    return estimate


def profile(view, rgb, depth, frame, model):
    z = rays.observe(depth, view.image.focal, view.rig)
    learned = rays.features(z, rgb).estimate("learned", model)
    # Compare the two response curves on exactly the same camera rays.
    keep = z.valid & np.isfinite(view.image.depth)
    direction = (
        D[keep] * [1 / view.image.focal, 1 / view.image.focal, 1]
    ) @ view.rig.rotation
    origin = -view.rig.translation @ view.rig.rotation
    top = origin + direction * ((0.032 - origin[2]) / direction[:, 2:])
    x, y = frame.coordinates(0.5 + top[:, 0], 0.083 + top[:, 1])
    selected = (abs(y) < 0.010) & (x >= -0.170) & (x <= -0.034)

    def read(residual):
        return transition(x[selected], z.height(residual[keep][selected]))

    return dict(direct=read(z.values), learned=read(learned))


def observe(pair, rgb, depth, pick, model):
    inputs(pair, rgb, depth)
    frame = Basis(*pick.anchor.point[:2], pick.chosen.angle)
    views = [
        profile(view, rgb[i], depth[i], frame, model) for i, view in enumerate(pair)
    ]
    # A single camera cannot supply the tail on its own. A missing edge or
    # inter-camera disagreement makes this correction unavailable.
    estimates = {"anchor": (0.0, 0.0)}
    for k in METHODS[1:]:
        a, b = (v[k] for v in views)
        estimates[k] = None if a is None or b is None or abs(a - b) > 0.008 else (a, b)
    return estimates


@dataclass(frozen=True)
class Offset:
    center_m: float
    radius_m: float

    def __post_init__(self):
        if (
            not math.isfinite(self.center_m)
            or not math.isfinite(self.radius_m)
            or abs(self.center_m) > 0.20
            or not 0 <= self.radius_m <= 0.08
        ):
            raise ValueError("invalid axial interval")

    @property
    def lo(self):
        return self.center_m - self.radius_m

    @property
    def hi(self):
        return self.center_m + self.radius_m

    def apply(self, eyes):
        if eyes is None:
            return None
        a, b = eyes
        return Offset(self.center_m + 0.5 * (a + b), self.radius_m + 0.5 * abs(a - b))
