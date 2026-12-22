"""Measured geometry around a candidate in the calibrated two-camera fixture.

The observer sees no obstacle list, object mask or simulated contact. A
clear corridor only concerns the initial vertical stroke of the virtual
gripper. It cannot establish that the rest of the trajectory is clear.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
from .proposal import D


@dataclass(frozen=True)
class Clearance:
    outcome: str
    raised: int
    covered: int
    bridge: int


def cloud(pair):
    """Transform only measured returns around the registered work area."""
    points = []
    for sample in pair:
        view = sample.image
        z = view.depth
        ok = np.isfinite(z) & (z > 0.2) & (z < 2.0)
        xyz = D[ok] * [1 / view.focal, 1 / view.focal, 1.0] * z[ok, None]
        table = sample.rig.table_point(xyz)
        near = (
            (np.abs(table[:, 0]) < 0.235)
            & (np.abs(table[:, 1]) < 0.235)
            & (table[:, 2] > -0.035)
            & (table[:, 2] < 0.24)
        )
        points.append(table[near].astype(np.float32))
    return np.concatenate(points, axis=0)


def check(points, reading):
    """Sample the observed sweep of the pad boxes on each side of the handle."""
    x = points[:, 0] - (reading.point[0] - 0.500)
    y = points[:, 1] - (reading.point[1] - 0.083)
    c, s = math.cos(reading.angle), math.sin(reading.angle)
    along = c * x + s * y
    across = c * y - s * x
    # Pads are 44 mm long and sweep out to 43 mm from the shaft.
    take = (np.abs(along) < 0.028) & (np.abs(across) < 0.050)
    a, b, z = along[take], across[take], points[take, 2]
    sides = np.abs(b) > 0.021
    inner = int(np.count_nonzero(sides & (z > 0.010)))
    # Require local support for high returns at the bridge. Isolated
    # disparity outliers in a broad footprint are not one connected object.
    high = z > 0.045
    if np.any(high):
        col = ((a[high] + 0.028) / 0.010).astype(np.int32)
        row = ((b[high] + 0.050) / 0.010).astype(np.int32)
        bridge = int(np.bincount(12 * col + row).max())
    else:
        bridge = 0
    # Eight bins per pad. Demand visible low table returns along the full
    # approach, including each inner and outer half of the pad corridor.
    support = sides & (np.abs(z) < 0.009)
    u = (a[support] / 0.014 + 2).astype(np.int32).clip(0, 3)
    v = b[support]
    group = u + 4 * (v < 0) + 8 * (np.abs(v) > 0.035)
    bins = np.bincount(group, minlength=16)
    covered = int(np.count_nonzero(bins >= 2))
    status = (
        "blocked"
        if inner >= 4 or bridge >= 3
        else ("unobserved" if covered < 16 else "clear")
    )
    return Clearance(status, inner, covered, bridge)


def supported(surface, patch):
    """Use the central pixel and the minimum score on its axial neighbors."""
    logits = surface.field(patch)
    h = logits.shape[0] // 2
    center = float(logits[h, h])
    around = float(
        min(logits[h - 1, h], logits[h + 1, h], logits[h, h - 1], logits[h, h + 1])
    )
    return center if around >= 0 else -math.inf
