"""Rerank measured alternative contacts only after a final grip veto."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path

import cv2 as cv
from active_grasp import confirm, contrast, policy, precise as P, tail
from arm_direct import estimate as E, reader as R
from arm_futures import candidates as C
from grasp_revisit import policy as previous, recording
from grip_depth import active as A, clearance, pair_review, placement
from grip_depth.contact import DESTINATION
from grip_search.choose import shift
from near_surface import landing
from rover_replay.records import canonical, digest, parse

METHODS = ("original", "first", "ranked", "robust", "strict")
RECONSIDER = ("paired_veto", "leverage")
SHIFTS = (0.0, *(s * mm / 1000 for mm in range(10, 33) for s in (1, -1)))
JITTER = 0.002
ROTATE = 0.03
MIN_SEPARATION = 0.003
TESTS = ("forward", "back", "left", "right", "ccw", "cw")


def jittered(item):
    """Sensitivity probes. These coordinates never enter any motion proposal."""
    axis = P.axis(item.angle)
    for vector in (axis, (-axis[1], axis[0])):
        for s in (1, -1):
            yield replace(item, point=P.shift_point(item.point, vector, s * JITTER))
    for s in (1, -1):
        yield replace(item, angle=item.angle + s * ROTATE)


def probe(item, cloud, texture, limit):
    if clearance.check(cloud, item).outcome != "clear":
        return False
    try:
        value = texture.corridor(item)["corroborated"]
    except ValueError:
        return False
    return 0 <= value <= limit


def measured(pair):
    """Enumerate the two observed anchors and their distinct reacquired returns."""
    seen = set()
    for view in pair:
        base = A._reading(view)
        for delta in SHIFTS:
            current = (
                A.offset_reading(
                    view.image, view.rig, base, delta, candidate=view.candidate
                )
                if delta
                else base
            )
            if current is None or (view.index, current.pixel) in seen:
                continue
            seen.add((view.index, current.pixel))
            yield base, current


def tail_agreement(estimates):
    a, b = estimates["learned"], estimates["direct"]
    return (
        a is not None
        and b is not None
        and max(abs(a.center_m), abs(b.center_m)) <= 0.040
        and max(a.radius_m, b.radius_m) <= 0.012
        and max(a.lo, b.lo) <= min(a.hi, b.hi)
    )


def receiver(d, estimates, depth, cloud, extra, readers, marker):
    """The original camera-only estimator followed by an independent final check."""
    est = estimates["learned"]
    poses, obstacles = P.envelope(cloud, extra, d, est)
    base = P.corrected(d, est.center_m, poses, obstacles)
    bank = C.options(base, est, poses, obstacles, d)
    state, actions = E.encode(base, bank, estimates, depth)
    scene = E.Scene(base, bank, state, actions, tuple(poses), obstacles)
    selected = R.choose(scene, marker, readers.model, "projected")
    if not C.admissible(base, selected.release.landing.offset_m, poses, obstacles):
        return None
    return selected


@dataclass(frozen=True)
class Candidate:
    choice: R.Selection
    shift_m: float
    contrast_score: float
    lever_lower: float
    support: tuple[bool, ...]

    def __post_init__(self):
        if (
            not self.choice.release.proposed
            or self.choice.radius_mm is None
            or not math.isfinite(self.margin)
            or not math.isfinite(self.contrast_score)
            or self.contrast_score < 0
            or not math.isfinite(self.lever_lower)
            or self.lever_lower < P.MIN_LEVER
            or len(self.support) != len(TESTS)
            or any(type(x) is not bool for x in self.support)
        ):
            raise ValueError("invalid candidate diagnostics")

    @property
    def margin(self):
        return self.choice.error_mm + self.choice.radius_mm

    @property
    def first_key(self):
        p = self.choice.release.choice.pick
        return (abs(self.shift_m - 0.024), -p.score, p.chosen.index, p.chosen.pixel)

    @property
    def rank_key(self):
        return (-sum(self.support), self.margin, *self.first_key)

    def record(self):
        d = self.choice.release
        return dict(
            grip=recording.describe(d),
            pick=asdict(d.choice.pick),
            shift_m=self.shift_m,
            paired=self.contrast_score,
            lower_m=self.lever_lower,
            perturbations=dict(zip(TESTS, self.support, strict=True)),
            accuracy_mm=self.margin,
            estimate=self.choice.record(),
            axes=C.axes(d).tolist(),
            landing=list(d.landing.offset_m),
            turn=d.landing.turn_rad,
        )


def alternatives(views, withheld, readers, marker, counts):
    spec, rgb, z = views
    bundle = readers.bundle
    # Recover the pre-veto pose for audit and to exclude its exact contact.
    origin = policy.inspect(
        spec, rgb, z, bundle.readers, bundle.model, bundle.limits, only="stationary"
    ).decisions["stationary"]
    if (
        not origin.proposed
        or origin.frames != withheld.frames
        or withheld.reason not in RECONSIDER
    ):
        raise ValueError("no independently observed grip to reconsider")
    n = origin.frames
    record = recording.prepare(spec, rgb, z)
    pair = record.initial if n == 5 else record.final
    color, depth = rgb[:, :n], z[:, :n]
    starting = origin.choice.pick.chosen
    origin_record = dict(
        pick=asdict(origin.choice.pick), frames=n, reason=withheld.reason
    )
    if n == 9:
        if record.missing < 0.16 or origin.first != "clearance":
            raise ValueError("different exposure budget")
        try:
            aligned = policy.shift_check(record.initial, pair)
        except ValueError:
            aligned = False
        if not aligned:
            counts["registration"] += 1
            return origin_record, ()
    models, rule, screen = bundle.readers
    try:
        height = rule.observe(pair)
        observed = screen.observe(pair, color, depth)
        texture = contrast.observe(pair, color, depth)
        pixels = list(measured(pair))
    except ValueError:
        counts["measurement"] += 1
        return origin_record, ()
    limit = readers.thresholds["corroborated"]
    points = clearance.cloud(pair)
    extra = observed.obstacles("color")
    cache = {}
    patches = {}

    def contact(view, pixel):
        key = (view.index, pixel)
        if key not in patches:
            patches[key] = clearance.supported(
                models.surface, A.crop(view.image, view.rig, pixel)
            )
        return patches[key]

    available = []
    counts["returns"] = len(pixels)
    for base, current in pixels:
        if (current.index, current.pixel) == (
            starting.index,
            starting.pixel,
        ) or math.dist(current.point[:2], starting.point[:2]) < MIN_SEPARATION:
            counts["same_contact"] += 1
            continue
        if not 0.36 <= current.point[0] <= 0.64 or abs(current.point[1]) > 0.24:
            counts["outside"] += 1
            continue
        if clearance.check(points, current).outcome != "clear":
            counts["raw"] += 1
            continue
        try:
            if rule.status(
                "height", height.measure(current)
            ) != "retained" or observed.veto("color", current):
                counts["height_color"] += 1
                continue
            value = texture.corridor(current)["corroborated"]
            if not 0 <= value <= limit:
                counts["paired"] += 1
                continue
            other = pair[1 - current.index]
            target = A._other_pixel(current, other)
            scores = (
                contact(pair[current.index], current.pixel),
                contact(other, target),
            )
            if not all(math.isfinite(s) and s >= models.surface.cutoff for s in scores):
                counts["surface"] += 1
                continue
        except ValueError:
            counts["support"] += 1
            continue
        pick = A.Pick(base, current, min(scores))
        cluster = None
        if n == 9:
            cluster = previous.prior_evidence(record.initial, pick)
            if cluster >= 4:
                counts["earlier"] += 1
                continue
        key = (base, current.angle)
        if key not in cache:
            ends = tail.observe(pair, color, depth, pick, bundle.model)
            cache[key] = {k: readers.offsets[k].apply(v) for k, v in ends.items()}
        estimates = cache[key]
        if not tail_agreement(estimates):
            counts["tail"] += 1
            continue
        axial = shift(pick)
        lower = axial - max(estimates[k].hi for k in ("direct", "learned"))
        if lower < P.MIN_LEVER:
            counts["leverage"] += 1
            continue
        target = placement.search(points, pick, DESTINATION, rotate=True)
        if not target.allowed:
            counts["landing"] += 1
            continue
        candidate = replace(
            origin,
            choice=replace(origin.choice, pick=pick),
            landing=target,
            prior_cluster=cluster,
        )
        checked = landing.replan(candidate, placement.background(points, pick), extra)
        if not checked.proposed:
            counts["placement"] += 1
            continue
        selected = receiver(checked, estimates, depth, points, extra, readers, marker)
        if selected is None:
            counts["release"] += 1
            continue
        checks = tuple(
            bool(probe(q, points, texture, limit)) for q in jittered(current)
        )
        available.append(Candidate(selected, axial, value, lower, checks))
    counts["available"] = len(available)
    if sum(counts.values()) != 2 * len(pixels):
        raise ValueError("missing measured candidate")
    return origin_record, tuple(available)


def indices(options):
    selected = dict.fromkeys(METHODS)
    if options:
        selected["first"] = min(range(len(options)), key=lambda i: options[i].first_key)
        winner = min(range(len(options)), key=lambda i: options[i].rank_key)
        selected["ranked"] = winner
        d = options[winner]
        if all(d.support):
            selected["robust"] = winner
            if d.choice.accepted(True):
                selected["strict"] = winner
    return selected


@dataclass(frozen=True)
class Plan:
    baseline: object
    primary: R.Selection | None
    origin: dict | None
    candidates: tuple
    counts: dict

    def __post_init__(self):
        if (
            (self.primary is not None) != self.baseline.proposed
            or (self.origin is not None) != (self.baseline.reason in RECONSIDER)
            or self.candidates
            and not self.origin
            or self.counts.get("available", 0) != len(self.candidates)
        ):
            raise ValueError("unauthorized alternate contact")
        for option in self.candidates:
            grip = option.choice.release
            original = self.origin["pick"]["chosen"]
            chosen = grip.choice.pick.chosen
            if (
                grip.frames != self.baseline.frames
                or math.dist(chosen.point[:2], original["point"][:2]) < MIN_SEPARATION
                or (chosen.index, chosen.pixel)
                == (
                    original["index"],
                    original["pixel"],
                )
            ):
                raise ValueError("reused vetoed contact")

    def commands(self):
        if self.primary:
            return dict.fromkeys(METHODS, self.primary.release)
        return {
            k: self.baseline if i is None else self.candidates[i].choice.release
            for k, i in indices(self.candidates).items()
        }

    def record(self):
        return dict(
            grip=recording.describe(self.baseline),
            original=self.primary.record() if self.primary else None,
            withheld=self.origin,
            counts=self.counts,
            choices=indices(self.candidates),
            candidates=[v.record() for v in self.candidates],
        )


def original(views, readers, marker):
    q = R.marker(marker)
    confirm.validate(readers.thresholds)
    scene = E.observe(*views, readers)
    primary = R.choose(scene, q, readers.model, "projected") if scene.bank else None
    return scene.source, primary


def review(views, readers, marker):
    source, primary = original(views, readers, marker)
    if source.reason not in RECONSIDER:
        return Plan(source, primary, None, (), {})
    counts = Counter()
    origin, options = alternatives(views, source, readers, marker, counts)
    return Plan(source, primary, origin, options, dict(counts))


def inspect(folder, marker):
    q = R.marker(marker)
    source = folder / "capture.json"
    if source.stat().st_size > 100_000:
        raise ValueError("oversize camera metadata")
    raw = source.read_bytes()
    spec = parse(raw)
    frames = pair_review.read_arrays(
        folder / "frames.npz", spec["sha256"], extended=True
    )
    readers = E.Readers.load()
    plan = review((spec, *frames), readers, q)
    return dict(
        format="alternative-contact-review-v1",
        scope="offline-diagnostic",
        approval=False,
        source=spec["source"],
        capture=digest(raw),
        profile=E.PROFILE,
        calibration=readers.key,
        marker_world_mm=q.tolist(),
        **plan.record(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--marker-mm", type=float, nargs=2, metavar=("X", "Y"), required=True
    )
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    report = inspect(a.capture, a.marker_mm)
    print(
        report["grip"]["outcome"],
        report["choices"],
        recording.save(a.output, canonical(report) + b"\n", a.verify),
    )


if __name__ == "__main__":
    main()
