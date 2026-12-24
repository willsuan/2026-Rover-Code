"""Paired identity plus a separate observed, cross-checked contact surface.

No scene category, random seed, truth mask or physics state is an input.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np

from .balance import offset_reading
from .center import recenter
from . import clearance
from .contact import locate
from .guard_trial import Pick
from .head_data import extract
from .head_observer import score
from .multiview import Reading
from .surface import crop


@dataclass(frozen=True)
class Choice:
    pick: Pick | None
    reason: str
    identity: float | None = None
    logit_a: float | None = None
    logit_b: float | None = None
    axis_error: float | None = None
    cross_error: float | None = None
    gap: float | None = None


def _reading(obs):
    proposal = obs.candidate
    center = recenter(obs.image, proposal)
    point, angle = locate(obs.rig, center.point_m, proposal.direction)
    return Reading(obs.index, point, angle, proposal.score, center.pixel)


def _other_pixel(reading, other):
    # Table registration is part of the fixture and must be measured on a rig.
    table = np.array([reading.point[0] - 0.500, reading.point[1] - 0.083, 0.032])
    q = other.rig.rotation @ table + other.rig.translation
    if not 0.2 < q[2] < 2.0:
        raise ValueError("projection")
    pix = tuple(int(round(79.5 + other.image.focal * v / q[2])) for v in q[:2])
    u, v = pix
    if not 1 <= u < 159 or not 1 <= v < 159:
        raise ValueError("border")
    depth = other.image.depth[v - 1 : v + 2, u - 1 : u + 2]
    # A local majority must observe this surface. A nearby offset cannot
    # establish support if the actual projected pixel is missing or occluded.
    agrees = np.abs(depth - q[2]) < 0.012
    if not agrees[1, 1] or np.count_nonzero(agrees) < 5:
        raise ValueError("depth_disagreement")
    return pix


def blunt_end(patch):
    """Veto an implausibly thick end on this fixture's nominal pick.

    Canonical cells are 4 mm square. On either side, require four of seven
    adjacent columns at a transverse offset of 66–90 mm to each show a
    solid section at least 76 mm long. Closing a small gap can only veto a
    proposal. No changed mask is ever used to confirm a contact.
    """
    raised = (patch[0, :38] > 63) & (patch[2, :38] > 110)
    closed = cv.morphologyEx(
        raised.astype(np.uint8), cv.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    runs = cv.erode(
        closed, np.ones((19, 1), np.uint8), borderType=cv.BORDER_CONSTANT, borderValue=0
    )
    return any(
        np.count_nonzero(np.any(side[:, 56:63], axis=0)) >= 4
        for side in (runs, runs[:, ::-1])
    )


def shifts(swept, refine):
    """All offsets must be remeasured within the original 32 mm limit."""
    if refine:
        if not swept:
            raise ValueError("refinement requires observed pad corridors")
        return (
            0.024,
            0.0,
            0.032,
            0.016,
            0.012,
            0.028,
            0.020,
            -0.010,
            -0.014,
            -0.016,
            -0.020,
            -0.024,
            -0.028,
            -0.032,
        )
    return (0.024, 0.0, 0.032, -0.016, -0.032) if swept else (0.024, 0.0)


def decide(pair, identifier, surface, *, swept=False, refine=False):
    offsets = shifts(swept, refine)
    patch = extract(pair)
    if patch is None:
        return Choice(None, "missing_geometry")
    logits = identifier.evaluate(patch)
    value = float(score(logits))
    flags = dict(identity=value, logit_a=float(logits[1]), logit_b=float(logits[2]))
    if value < identifier.cutoff or min(logits[1:]) <= 0:
        return Choice(None, "identity", **flags)
    if any(blunt_end(view) for view in patch):
        return Choice(None, "blunt_end", **flags)
    try:
        readings = [_reading(x) for x in pair]
    except ValueError:
        return Choice(None, "registration", **flags)
    a, b = readings
    diff = math.remainder(b.angle - a.angle, math.tau)
    delta = np.subtract(b.point[:2], a.point[:2])
    yaw = a.angle + 0.5 * diff
    across = abs(math.cos(yaw) * delta[1] - math.sin(yaw) * delta[0])
    gap = float(np.linalg.norm(delta))
    flags.update(axis_error=abs(diff), cross_error=float(across), gap=gap)
    if abs(diff) > 0.11 or across > 0.0075 or gap > 0.035:
        return Choice(None, "geometry_disagreement", **flags)
    # Resolve both views for each preference before trying another section.
    points = clearance.cloud(pair) if swept else None
    blocked = False

    def contact(patch):
        return clearance.supported(surface, patch) if swept else surface.score(patch)

    for shift in offsets:
        choices = []
        for k, base in enumerate(readings):
            now, other = pair[k], pair[1 - k]
            item = (
                offset_reading(now.image, now.rig, base, shift, candidate=now.candidate)
                if shift
                else base
            )
            if item is None:
                continue
            if swept and clearance.check(points, item).outcome != "clear":
                blocked = True
                continue
            try:
                pixel = _other_pixel(item, other)
                primary = contact(crop(now.image, now.rig, item.pixel))
                if primary < surface.cutoff:
                    continue
                check = contact(crop(other.image, other.rig, pixel))
            except ValueError:
                continue
            lower = min(primary, check)
            if lower >= surface.cutoff:
                rank = (lower, base.score, -base.index)
                choices.append((rank, Pick(base, item, lower)))
        if choices:
            return Choice(max(choices, key=lambda x: x[0])[1], "observed", **flags)
    return Choice(None, "clearance" if blocked else "surface", **flags)
