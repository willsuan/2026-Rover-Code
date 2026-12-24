"""Search only after a height veto. All candidates are observed in both views."""

from __future__ import annotations
from dataclasses import dataclass, replace
from collections import Counter
import math
import numpy as np
from grip_depth import active as A, clearance as C, placement
from grip_depth.contact import DESTINATION
from grasp_revisit import policy as P, recording as R
from low_obstacles import screen as S


OFFSETS = tuple(
    dict.fromkeys(
        (
            *A.shifts(True, True),
            *(v * 0.001 for v in range(10, 33, 2)),
            *(-v * 0.001 for v in range(10, 33, 2)),
        )
    )
)
METHODS = ("adaptive", "height", "alternate", "first", "balance")


def shift(pick):
    a = pick.chosen
    along, lateral = np.subtract(a.point[:2], pick.anchor.point[:2])
    return float(along * math.cos(a.angle) + lateral * math.sin(a.angle))


@dataclass(frozen=True)
class Proposal:
    inspection: P.Inspection
    scores: S.Scores
    source: str

    @property
    def merit(self):
        candidate = self.inspection.choice.pick
        # Prefer less lever arm. At a tie favor a stronger worst-view
        # contact score, then lower height evidence and lower view index.
        return (
            -abs(shift(candidate) - 0.024),
            candidate.score,
            -self.scores.height,
            -candidate.chosen.index,
        )


def candidates(pair, record, parent, models, evidence, rule, counts):
    """Inherit identity/registration only from an already approved parent."""
    if not parent.proposed:
        raise ValueError("requires an approved inspection")
    if parent.frames == 9:
        if (
            parent.first != "clearance"
            or record.missing < 0.16
            or not P.aligned(record.initial, pair)
        ):
            raise ValueError("invalid repeated inspection")
    elif parent.frames != 5:
        raise ValueError("unknown exposure window")
    points = C.cloud(pair)
    bases = tuple(A._reading(obs) for obs in pair)
    if {b.index for b in bases} != {0, 1}:
        raise ValueError("missing second view")
    seen = set()
    contacts = {}

    def contact(view, pixel):
        key = (view.index, *pixel)
        if key not in contacts:
            contacts[key] = C.supported(
                models.surface, A.crop(view.image, view.rig, pixel)
            )
        return contacts[key]

    for delta in OFFSETS:
        options = []
        for k, base in enumerate(bases):
            view, other = pair[k], pair[1 - k]
            measured = (
                A.offset_reading(
                    view.image, view.rig, base, delta, candidate=view.candidate
                )
                if delta
                else base
            )
            if measured is None:
                counts["no_cross_section"] += 1
                continue
            # Within a view, a point is an actual measured return. Requests
            # mapped to that same return provide no additional evidence.
            if measured in seen:
                counts["same_pixel"] += 1
                continue
            seen.add(measured)
            if C.check(points, measured).outcome != "clear":
                counts["sweep"] += 1
                continue
            try:
                signals = evidence.measure(measured)
            except ValueError:
                counts["coverage"] += 1
                continue
            if rule.status("height", signals) != "retained":
                counts["height"] += 1
                continue
            try:
                corresponding = A._other_pixel(measured, other)
                a = contact(view, measured.pixel)
                if not math.isfinite(a) or a < models.surface.cutoff:
                    counts["surface"] += 1
                    continue
                b = contact(other, corresponding)
                if not math.isfinite(b) or b < models.surface.cutoff:
                    counts["surface"] += 1
                    continue
            except ValueError:
                counts["reciprocal"] += 1
                continue
            value = min(a, b)
            pick = A.Pick(base, measured, value)
            cluster = None
            if parent.frames == 9:
                cluster = P.prior_evidence(record.initial, pick)
                if cluster >= 4:
                    counts["prior"] += 1
                    continue
            landing = placement.search(points, pick, DESTINATION, rotate=True)
            if not landing.allowed:
                counts["landing"] += 1
                continue
            choice = replace(parent.choice, pick=pick)
            decision = replace(
                parent, choice=choice, landing=landing, prior_cluster=cluster
            )
            option = Proposal(decision, signals, "additional")
            options.append(((value, base.score, -base.index), option))
            counts["available"] += 1
        for _, value in sorted(options, key=lambda x: x[0], reverse=True):
            yield value


def decline(original, reason):
    choice = replace(original.choice, pick=None, reason=reason)
    return replace(original, choice=choice, landing=None, reason=reason)


@dataclass(frozen=True)
class Search:
    decisions: dict
    status: str
    counts: dict

    def __post_init__(self):
        if tuple(self.decisions) != METHODS:
            raise ValueError("missing grip decisions")
        parent = self.decisions["adaptive"]
        for k, d in self.decisions.items():
            if d.frames != parent.frames or (d.proposed and not parent.proposed):
                raise ValueError("unavailable observation")
            if k != "adaptive" and self.status != "veto" and d.proposed and d != parent:
                raise ValueError("alternative without a height veto")


def inspect(record, models, rule):
    """There is no public entry point that accepts preauthorized actions."""
    choices = R.compare(record, models)
    parent = choices["adaptive"]

    def stop(status):
        refused = decline(parent, status)
        results = dict.fromkeys(METHODS, refused)
        results["adaptive"] = parent
        return Search(results, status, {})

    if not parent.proposed:
        return stop("parent_declined")
    pair = record.initial if parent.frames == 5 else record.final
    try:
        evidence = rule.observe(pair)
        observed = evidence.measure(parent.choice.pick.chosen)
    except ValueError:
        return stop("unsupported")
    status = rule.status("height", observed)
    if status == "retained":
        return Search(dict.fromkeys(METHODS, parent), status, {})
    if status != "veto":
        return stop(status)
    hold = decline(parent, "height_veto")
    coarse = choices["current" if parent.frames == 5 else "longer"]
    available = []
    if coarse.proposed and coarse.frames == parent.frames:
        try:
            support = evidence.measure(coarse.choice.pick.chosen)
        except ValueError:
            support = None
        if rule.status("height", support) == "retained":
            available.append(Proposal(coarse, support, "alternate"))
    original = available[0].inspection if available else hold
    counts = Counter()
    available.extend(candidates(pair, record, parent, models, evidence, rule, counts))
    result = Search(
        dict(
            adaptive=parent,
            height=hold,
            alternate=original,
            first=available[0].inspection if available else hold,
            balance=max(available, key=lambda q: q.merit).inspection
            if available
            else hold,
        ),
        status,
        dict(counts),
    )
    return result
