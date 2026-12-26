"""Paired stationary grip comparison. Receives pixels and calibrated readers only.

The guarded treatment keeps the raw clearance veto. Four ablations test
whether distinguishing scattered high returns from blocked approaches is
worth the contact risk. No kernel creates a contact pixel or landing point.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import math

import numpy as np

from grasp_revisit import policy as P, recording as R
from grip_depth import active as A, clearance as C, placement
from grip_depth.contact import DESTINATION
from grip_search import choose as B
from near_surface import landing as L

from . import color, motion as M, rays as K

SCORE = {
    "witness": "point",
    **{k: k for k in M.METHODS},
    "stationary": "learned",
    "guided": "joint",
    "guarded": "learned",
}
HEADWARD = ("guided", "guarded")
METHODS = ("baseline", *SCORE)
OFFSETS = tuple(sorted(B.OFFSETS, key=lambda x: (abs(x - 0.024), -x)))


@dataclass(frozen=True)
class Result:
    decisions: dict
    agreement: dict
    stage: str
    counts: dict
    adaptive_reason: str
    initial_selection: bool

    def __post_init__(self):
        baseline = self.decisions["baseline"]
        if tuple(self.decisions) not in (
            METHODS,
            *(("baseline", k) for k in METHODS[1:]),
        ):
            raise ValueError("incomplete comparison")
        for d in self.decisions.values():
            if (
                d.frames != baseline.frames
                or (d.frames == 5 and d != baseline)
                or (baseline.proposed and d.proposed and d != baseline)
            ):
                raise ValueError("changed timing or previously accepted grip")


def corrected(features, pair, method, model):
    adjusted = []
    for f, v in zip(features, pair, strict=True):
        raw = v.image.depth
        value = f.estimate(method, model)
        depth = f.rays.depth(value)
        z = np.where(
            (raw > 0.2) & (raw < 2.0) & (depth > 0.2) & (depth < 2.0), depth, raw
        )
        adjusted.append(replace(v, image=replace(v.image, depth=z)))
    return tuple(adjusted)


def shift_check(first, later):
    """Keep the original heading and transverse checks at each camera.

    The candidate may slide axially along the observed shaft between the
    windows. A separate disjoint-window test corroborates lack of motion.
    """
    for a, b in zip(first, later, strict=True):
        if (
            a.index != b.index
            or a.image.focal != b.image.focal
            or not np.array_equal(a.rig.rotation, b.rig.rotation)
            or not np.array_equal(a.rig.translation, b.rig.translation)
        ):
            raise ValueError("changed calibration")
        x, y = A._reading(a), A._reading(b)
        dx, dy = np.subtract(y.point[:2], x.point[:2])
        if (
            abs(math.remainder(x.angle - y.angle, math.tau)) > 0.08
            or math.hypot(dx, dy) > 0.05
            or abs(math.cos(x.angle) * dy - math.sin(x.angle) * dx) > 0.005
        ):
            return False
    return True


def alternatives(record, final, readers, pending, adjusted, observed, height, counts):
    pair = record.final
    models, rule, _ = readers
    points = C.cloud(pair)
    obstacles = observed.obstacles("color")
    bases = tuple(A._reading(v) for v in pair)
    seen = set()
    contacts = {}

    def contact(view, pixel):
        key = (view.index, pixel)
        if key not in contacts:
            patch = A.crop(view.image, view.rig, pixel)
            contacts[key] = C.supported(models.surface, patch)
        return contacts[key]

    for delta in OFFSETS:
        if delta < 0 and all(k in HEADWARD for k in pending):
            return
        options = []
        for v, base in zip(pair, bases, strict=True):
            item = (
                A.offset_reading(v.image, v.rig, base, delta, candidate=v.candidate)
                if delta
                else base
            )
            if item is None or item in seen:
                continue
            seen.add(item)
            counts["tested"] += 1
            if not 0.36 <= item.point[0] <= 0.64 or abs(item.point[1]) > 0.24:
                counts["outside_bench"] += 1
                continue
            clearance = C.check(points, item)
            if clearance.covered != 16 or clearance.bridge >= 3:
                counts["occluded"] += 1
                continue
            if clearance.outcome == "clear":
                allowed = [k for k in pending if k not in HEADWARD or delta >= 0]
                if not allowed:
                    counts["rearward"] += 1
                    continue
            else:
                if not any(k in adjusted for k in pending):
                    counts["sweep"] += 1
                    continue
                probe = A.Pick(base, item, 0.0)
                if P.prior_evidence(pair, probe) >= 4:
                    counts["coherent_obstacle"] += 1
                    continue
                allowed = [
                    k
                    for k in pending
                    if k in adjusted and C.check(adjusted[k], item).outcome == "clear"
                ]
            if not allowed:
                counts["sweep"] += 1
                continue
            try:
                if rule.status(
                    "height", height.measure(item)
                ) != "retained" or observed.veto("color", item):
                    counts["veto"] += 1
                    continue
                other = pair[1 - v.index]
                px = A._other_pixel(item, other)
                scores = contact(v, item.pixel), contact(other, px)
                if not all(
                    math.isfinite(q) and q >= models.surface.cutoff for q in scores
                ):
                    counts["contact_patch"] += 1
                    continue
            except ValueError:
                counts["unsupported"] += 1
                continue
            score = min(scores)
            pick = A.Pick(base, item, score)
            cluster = P.prior_evidence(record.initial, pick)
            if cluster >= 4:
                counts["prior"] += 1
                continue
            landing = placement.search(points, pick, DESTINATION, rotate=True)
            if not landing.allowed:
                counts["landing"] += 1
                continue
            choice = replace(final.choice, reason="observed", pick=pick)
            d = P.Inspection(9, choice, landing, "observed", "clearance", cluster)
            updated = L.replan(d, placement.background(points, pick), obstacles)
            if not updated.proposed:
                counts["placement"] += 1
                continue
            options.append(((score, base.score, -base.index), allowed, updated))
        for _, allowed, option in sorted(options, key=lambda row: row[0], reverse=True):
            for k in allowed:
                if k in pending:
                    pending.remove(k)
                    yield k, option
        if not pending:
            return


def inspect(spec, rgb, z, readers, model, limits, *, only=None):
    """Inspect one validated record, optionally executing just one treatment."""
    if set(limits) != set(M.METHODS) or not all(
        type(v) is float and 0 < v < 0.5 for v in limits.values()
    ):
        raise ValueError("uncalibrated disagreement")
    if only is not None and only not in METHODS[1:]:
        raise ValueError("unknown grip method")
    if np.isinf(z).any() or (z <= 0).any():
        raise ValueError("invalid depth")
    branches = METHODS[1:] if only is None else (only,)
    record = R.prepare(spec, rgb, z)
    prior = color.search(record, rgb, z, readers)
    baseline = prior.decision
    values = dict.fromkeys(("baseline", *branches), baseline)
    counts = Counter()
    agreement = {}

    def finish(stage):
        return Result(
            values,
            agreement,
            stage,
            dict(counts),
            prior.adaptive.reason,
            prior.adaptive.choice.pick is not None,
        )

    if baseline.frames == 5:
        return finish("prefix")
    pair = record.final
    methods = tuple(dict.fromkeys(SCORE[k] for k in branches))
    agreement = M.calculate(pair, rgb, z, model, methods)
    scores = M.scores(agreement)
    pending = []
    for k in branches:
        source = SCORE[k]
        if scores[source] > limits[source]:
            values[k] = B.decline(baseline, "motion")
        else:
            pending.append(k)
    if not pending:
        return finish("motion")
    stage = prior.adaptive.reason
    if baseline.proposed or stage not in ("clearance", "unstable"):
        return finish("inherited")
    _, rule, screen = readers
    final = prior.final
    if (
        record.missing < 0.16
        or final is None
        or final.choice.identity is None
        or (stage == "clearance" and final.reason != "clearance")
        or (stage == "unstable" and not final.proposed)
    ):
        raise ValueError("missing initial exposure or identity")
    try:
        if not shift_check(record.initial, pair):
            return finish("misregistered")
        height = rule.observe(pair)
        observed = screen.observe(pair, rgb, z)
    except ValueError:
        return finish("unsupported")
    clouds = {}
    if any(k in M.METHODS for k in pending):
        features = [
            K.features(K.observe(z[v.index], v.image.focal, v.rig), rgb[v.index])
            for v in pair
        ]
        clouds = {
            k: C.cloud(corrected(features, pair, k, model))
            for k in pending
            if k in M.METHODS
        }
    values.update(
        alternatives(record, final, readers, pending, clouds, observed, height, counts)
    )
    return finish(stage)
