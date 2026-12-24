"""Review up to nine stationary frames per view. No truth or actuator channel."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import numpy as np
from grip_depth import active, clearance, placement
from grip_depth.contact import DESTINATION

POLICIES = ("current", "fine", "longer", "adaptive")


@dataclass(frozen=True)
class Inspection:
    frames: int
    choice: active.Choice
    landing: placement.Landing | None
    reason: str
    first: str
    prior_cluster: int | None = None

    @property
    def proposed(self):
        return (
            self.reason == "observed"
            and self.choice.pick is not None
            and self.landing is not None
            and self.landing.allowed
        )


def inspect(pair, head, surface, *, refine=False, frames=5):
    if tuple(x.index for x in pair) != (0, 1) or frames not in (5, 9):
        raise ValueError("two registered observations required")
    choice = active.decide(pair, head, surface, swept=True, refine=refine)
    landing = None
    why = choice.reason
    if choice.pick:
        if (
            clearance.check(clearance.cloud(pair), choice.pick.chosen).outcome
            != "clear"
        ):
            raise ValueError("clearance disagreement")
        landing = placement.plan(pair, choice.pick, DESTINATION, rotate=True)
        if not landing.allowed:
            why = "landing"
    return Inspection(frames, choice, landing, why, why)


def missing_fraction(depth):
    if (
        not isinstance(depth, np.ndarray)
        or depth.dtype != np.float32
        or depth.shape != (2, 5, 160, 160)
        or np.isinf(depth).any()
        or (depth <= 0.0).any()
    ):
        raise ValueError("bad initial depth")
    return float(np.isnan(depth).mean())


def requests_more(inspection, missing):
    if not (0 <= missing <= 1 and inspection.frames == 5):
        raise ValueError("invalid initial screen")
    return inspection.reason == "clearance" and missing >= 0.16


def prior_evidence(pair, pick):
    """Count corroborated high returns in the same pad corridors in the initial burst.

    A compact obstruction survives temporal fusion. Isolated high returns do
    not constitute that evidence. This can only veto a new nine-frame pick.
    """
    reading = pick.chosen
    points = clearance.cloud(pair)
    x, y, z = points.T
    dx = x - (reading.point[0] - 0.500)
    dy = y - (reading.point[1] - 0.083)
    c, s = math.cos(reading.angle), math.sin(reading.angle)
    a = c * dx + s * dy
    b = np.abs(c * dy - s * dx)
    elevated = (
        (np.abs(a) < 0.028) & (b < 0.050) & (((b > 0.021) & (z > 0.010)) | (z > 0.045))
    )
    hits = points[elevated, :2]
    if len(hits) == 0:
        return 0
    # Bound temporary storage. Four distinct returns in a 6 mm neighborhood
    # flag an obstacle even if the longer burst changes the depth estimates.
    if len(hits) > 256:
        return len(hits)
    delta = hits[:, None, :] - hits[None, :, :]
    return int(((delta**2).sum(-1) < 0.006**2).sum(-1).max())


def aligned(first, later):
    if tuple(v.index for v in first) != (0, 1) or tuple(v.index for v in later) != (
        0,
        1,
    ):
        raise ValueError("mismatched views")
    for f, g in zip(first, later, strict=True):
        if (
            f.image.focal != g.image.focal
            or not np.array_equal(f.rig.rotation, g.rig.rotation)
            or not np.array_equal(f.rig.translation, g.rig.translation)
        ):
            raise ValueError("changed calibration")
        try:
            a, b = active._reading(f), active._reading(g)
        except ValueError:
            return False
        t = math.remainder(a.angle - b.angle, math.tau)
        lateral = math.cos(a.angle) * (b.point[1] - a.point[1]) - math.sin(a.angle) * (
            b.point[0] - a.point[0]
        )
        if abs(t) > 0.08 or math.dist(a.point, b.point) > 0.015 or abs(lateral) > 0.005:
            return False
    return True


def finish(initial, missing, first, later):
    """Only ask for the four more exposures when the first result needs them."""
    if not requests_more(initial, missing):
        return initial
    pair, second = later()
    if second.frames != 9:
        raise ValueError("incomplete repeated observation")
    second = replace(second, first=initial.reason)
    if not second.proposed:
        return second
    if not aligned(first, pair):
        return replace(second, reason="unstable")
    cluster = prior_evidence(first, second.choice.pick)
    return replace(
        second,
        prior_cluster=cluster,
        reason="earlier_obstacle" if cluster >= 4 else second.reason,
    )
