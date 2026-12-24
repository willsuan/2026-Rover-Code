"""Aim at the center of a measurable arrival interval, before motion starts."""

from __future__ import annotations
from dataclasses import dataclass, replace

import numpy as np

from corridor_study import choice, paths, surface
from trajectory_study.route import Route
from rover_replay.records import finite
from . import region

AIM = 1.22


def hold(reason):
    return choice.Proposal(None, reason, 0, 0, None, None, None, None, None, 0)


@dataclass(frozen=True)
class Guide:
    # A measured y can extend beyond the original route generator. It is
    # only a geometric anchor for the section of the post-centered arc.
    length: float
    offset: float
    bow: float


def retime(proposal, aim):
    if proposal.held:
        return proposal
    command = proposal.command
    if isinstance(command, Route):
        poses, _ = command.sample(np.arange(paths.MOVING + 1))
        _, rates = command.sample(np.arange(paths.MOVING) + 0.5)
        command = paths.Scheduled(poses, rates)
    return region.Approach(
        **vars(replace(proposal, command=command)), terminal=(0.0, aim)
    )


@dataclass(frozen=True)
class Target:
    """Receives an observation only after a separate time and identity check."""

    xy: tuple[float, float] | None
    why: str = ""
    aim: float = AIM
    widen: float = 0.0
    flexible: bool = True

    def __post_init__(self):
        if (
            not finite(self.aim, self.widen)
            or not 1.19 <= self.aim <= 1.25
            or not 0.0 <= self.widen <= 0.2
            or type(self.flexible) is not bool
            or (self.xy is None) != bool(self.why)
        ):
            raise ValueError("measured approach")
        if self.xy is not None and (len(self.xy) != 2 or not finite(*self.xy)):
            raise ValueError("measured point")

    def __call__(self, route, origin, mapping, cfg):
        if self.xy is None:
            return hold(self.why)
        if np.linalg.norm(region.mapped(route) - self.xy) > 0.36:
            return hold("map_disagreement")
        x, y = self.xy
        base = x - self.aim
        guide = Guide(x - region.STANDOFF, y, route.bow)
        if 2.4 <= base <= 3.3 and abs(y) <= 0.5:
            proposed = Route(base, y, route.bow)
            fixed = choice.resolve(
                "detour",
                proposed,
                origin,
                mapping.preview,
                cfg,
                contour=mapping.contour,
            )
            fixed = retime(fixed, self.aim)
            if (
                not fixed.held
                and region.post_margin(guide, fixed.command.poses[None])[0] < 0.51
            ):
                fixed = hold("post_clearance")
        else:
            fixed = hold("outside_route_family")
        if not self.flexible or (not fixed.held and fixed.chosen_gap >= self.widen):
            return fixed
        seen = surface.survey(
            mapping.preview, height=cfg.threshold, contour=mapping.contour
        )
        if seen.reason:
            return hold(seen.reason)
        alternative = region.search(
            guide, origin, seen, cfg, fixed.original_gap, aim=self.aim
        )
        if alternative is None or (
            not fixed.held and alternative.chosen_gap <= fixed.chosen_gap + 0.015
        ):
            return fixed
        return replace(
            alternative,
            eligible=alternative.eligible + fixed.eligible,
            candidates=alternative.candidates + fixed.candidates,
        )


def visual(request, hint, now, **kwargs):
    point = hint.at(request, now)
    return Target(
        point, "" if point is not None else (hint.reason or "expired_survey"), **kwargs
    )
