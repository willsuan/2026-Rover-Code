"""Estimate a local cross-section on a proposed shaft from measured axial depth."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .proposal import plane, D, SIZE


@dataclass(frozen=True)
class Center:
    pixel: tuple[int, int] | None
    point_m: tuple[float, float, float] | None
    shift_m: float | None
    support: int
    reason: str


def refuse(reason):
    return Center(None, None, None, 0, reason)


def recenter(view, candidate):
    """Find the upper plate center, excluding low side-wall returns.

    Restricted to a level support patch and a 32 mm nominal tool thickness.
    Retain only points with direct support at a measured pixel. No label,
    registration truth or renderer state enters this calculation.
    """
    if candidate.pixel is None:
        return refuse("no_candidate")
    z = view.depth
    f = view.focal
    try:
        normal, h, _, _ = plane(z, f)
    except ValueError:
        return refuse("no_plane")
    direction = np.asarray(candidate.direction)
    side = np.cross(direction, normal)
    center = np.asarray(candidate.point_m)
    x, y = candidate.pixel
    # The observation may land on a side face. Find the midline of the
    # locally visible upper surface from overlapping axial sections.
    patch = np.s_[
        max(y - 28, 0) : min(y + 29, SIZE), max(x - 28, 0) : min(x + 29, SIZE)
    ]
    d = z[patch]
    valid = np.isfinite(d) & (d > 0.2) & (d < 2.0)
    xyz = D[patch][valid] * [1 / f, 1 / f, 1] * d[valid, None]
    height = h - np.einsum("ij,j->i", xyz, normal)
    u = np.einsum("ij,j->i", xyz - center, direction)
    v = np.einsum("ij,j->i", xyz - center, side)
    keep = (
        (height > 0.023) & (height < 0.043) & (np.abs(v) < 0.031) & (np.abs(u) < 0.050)
    )
    if np.count_nonzero(keep) < 40:
        return refuse("low_support")
    positions = []
    for mid in np.linspace(-0.036, 0.036, 7):
        lateral = v[keep & (np.abs(u - mid) < 0.009)]
        if len(lateral) < 8:
            continue
        lo, hi = np.quantile(lateral, [0.09, 0.91])
        if 0.012 < hi - lo < 0.037:
            positions.append(((lo + hi) / 2, mid))
    if len(positions) < 3:
        return refuse("unreliable_cross_section")
    offsets = np.array([p for p, _ in positions])
    shift = float(np.median(offsets))
    if abs(shift) > 0.019 or np.median(np.abs(offsets - shift)) > 0.0045:
        return refuse("ambiguous_plate")
    central = keep & (np.abs(u) < 0.016) & (np.abs(v - shift) < 0.006)
    if not np.any(central):
        return refuse("occluded_center")
    cost = (
        np.square(v - shift) + np.square(0.58 * u) + np.square(0.27 * (height - 0.032))
    )
    best = int(np.argmin(np.where(central, cost, math.inf)))
    pos = xyz[best]
    px = int(round(float(79.5 + f * pos[0] / pos[2])))
    py = int(round(float(79.5 + f * pos[1] / pos[2])))
    return Center((px, py), tuple(map(float, pos)), shift, len(positions), "observed")
