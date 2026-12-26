"""Search a measured release footprint with a fixed grip and a free final yaw."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from math import hypot
from pathlib import Path

import cv2 as cv
import numpy as np
from arm_direct import estimate as E, projection as P, reader as R
from arm_futures import candidates as C
from grasp_revisit import recording
from grip_depth import pair_review
from rover_replay.records import canonical, digest, parse

GEOMETRY = ("fixed_geometry", "moving_geometry")
CAMERA = ("fixed", "coarse", "limited", "fine", "guarded", "fixed_veto", "guarded_veto")
METHODS = GEOMETRY + CAMERA
MAX_TURN = 1.0
LIMIT = 0.25
TURNS = tuple(k / 20 for k in range(-20, 21))
COARSE = TURNS[::5]
MM = 5.0
INSETS = (0.0, 1.1, 3.25)
YAW = 0.025
SHIFTS = ((0.0, 0.0), (0.001, 0.0), (-0.001, 0.0), (0.0, 0.001), (0.0, -0.001))
TESTS = 3 * len(SHIFTS)


def rotated(d, turn):
    if not np.isfinite(turn) or abs(turn) > MAX_TURN:
        raise ValueError("unsupported wrist turn")
    return replace(d, landing=replace(d.landing, turn_rad=turn))


def reachable(space, request, inset):
    """A successful projection must lie in the 5 mm ball around the request.

    Drop boxes disjoint from its bounding square and reject any one box
    covering that square. Keep the original geometry for the final check.
    """
    if not space.supported:
        return None, "anchor_limit"
    if not 0 <= inset < MM:
        raise ValueError("invalid clearance inset")
    disks = space.disks.copy()
    disks[:, 2] -= inset
    if np.any(np.linalg.norm(disks[:, :2] - request, axis=1) > disks[:, 2] + MM + 1e-9):
        return None, "out_of_reach"
    boxes = space.boxes + np.array([-inset, -inset, inset, inset])
    high = request + MM
    low = request - MM
    near = np.all((boxes[:, :2] < high) & (boxes[:, 2:] > low), axis=1)
    boxes = boxes[near]
    if np.any(np.all((boxes[:, :2] < low) & (boxes[:, 2:] > high), axis=1)):
        return None, "blocked"
    return P.Domain(disks, boxes), None


def sensitivity(scene, d):
    """Count endpoint rechecks. Each perturbation leaves the actual command fixed."""
    p = np.asarray(d.landing.offset_m)
    count = 0
    for step in (0.0, YAW, -YAW):
        turn = d.landing.turn_rad + step
        if abs(turn) > MAX_TURN:
            continue
        shifted = rotated(d, turn)
        for delta in SHIFTS:
            count += int(C.admissible(shifted, p + delta, scene.poses, scene.obstacles))
    return count


@dataclass(frozen=True)
class Option:
    release: object
    request_mm: tuple
    chosen_mm: tuple
    radius_mm: float | None
    error_mm: float
    inset_mm: float
    checks: int | None
    measured: int

    @property
    def turn(self):
        return self.release.landing.turn_rad

    @property
    def guarded(self):
        return (
            self.checks == TESTS
            and self.radius_mm is not None
            and self.error_mm + self.radius_mm <= MM
        )

    def record(self):
        return dict(
            request_mm=list(self.request_mm),
            chosen_mm=list(self.chosen_mm),
            radius_mm=self.radius_mm,
            error_mm=self.error_mm,
            inset_mm=self.inset_mm,
            checks=self.checks,
            guarded=self.guarded,
            measured=self.measured,
            turn=self.turn,
            landing=list(self.release.landing.offset_m),
            axes=C.axes(self.release).tolist(),
        )


def propose(scene, turned, request, radius, space, inset, *, guard):
    domain, status = reachable(space, request, inset)
    if domain is None:
        return None, status
    candidates, status = P.nearest(domain, request)
    for n, p in enumerate(candidates[: P.MAX_CHECKS], 1):
        error = hypot(*(p - request))
        if error > MM:
            return None, "outside"
        offset = p @ C.axes(turned) / 1000
        if not C.admissible(turned, offset, scene.poses, scene.obstacles):
            continue
        landing = replace(turned.landing, offset_m=tuple(map(float, offset)))
        d = replace(turned, landing=landing)
        tests = (
            sensitivity(scene, d)
            if guard and radius is not None and error + radius <= MM
            else None
        )
        return Option(
            d,
            tuple(map(float, request)),
            tuple(map(float, p)),
            radius,
            error,
            inset,
            tests,
            n,
        ), status
    return None, "screen" if candidates else status


def original(scene, point, model, geometry):
    mode = "projected_geometry" if geometry else "projected"
    old = R.choose(scene, point, model, mode)
    return Option(
        old.release,
        tuple(old.request_mm),
        tuple(old.chosen_mm),
        old.radius_mm,
        old.error_mm,
        0.0,
        None,
        0,
    )


def nearby(turn, base):
    return abs(turn - base) <= LIMIT + 1e-9


def eligible(method, turn, base):
    if method == "coarse":
        return turn in COARSE
    if method == "limited":
        return nearby(turn, base)
    return method in ("fine", "moving_geometry", "guarded", "guarded_veto")


def rank(candidate, base, guard):
    movement = abs(candidate.turn - base.turn)
    if guard:
        return (
            round(movement, 9),
            candidate.error_mm + candidate.radius_mm,
            abs(candidate.turn),
            candidate.turn,
        )
    return (
        round(candidate.error_mm, 9),
        round(movement, 9),
        abs(candidate.turn),
        candidate.turn,
    )


def projection(scene, turn, center, point, model, geometry):
    d = rotated(scene.source, turn)
    if geometry:
        offset, radius = np.zeros(2), None
    else:
        state = scene.state.copy()
        state[4] = turn
        estimate = model.predict(state)
        offset, radius = estimate.offset_mm, estimate.radius_mm
    request = C.axes(d) @ point - center - offset
    return d, request, radius


def options(scene, base, point, model, geometry, methods):
    """Return candidates, the tried headings, and counts of unsuccessful searches."""
    counts = Counter()
    choices = []
    history = []
    if base.error_mm <= MM or not scene.poses:
        return choices, history, {}
    guard = any(k in ("guarded", "guarded_veto") for k in methods)
    angles = sorted(
        (
            t
            for t in TURNS
            if t != base.turn and any(eligible(k, t, base.turn) for k in methods)
        ),
        key=lambda a: (round(abs(a - base.turn), 9), abs(a), a),
    )
    _, center = R.fallback(scene, C.axes(scene.source) @ point)
    stop = None
    for turn in angles:
        if stop is not None and abs(turn - base.turn) > stop + 1e-9:
            break
        d, request, radius = projection(scene, turn, center, point, model, geometry)
        space = P.domain(d, scene.poses, scene.obstacles)
        tests = []
        for inset in INSETS if guard else (0.0,):
            candidate, status = propose(
                scene, d, request, radius, space, inset, guard=guard
            )
            counts[status] += 1
            i = None
            if candidate:
                i = len(choices)
                choices.append(candidate)
            tests.append(dict(inset_mm=inset, status=status, index=i))
            if candidate and candidate.guarded:
                if set(methods) <= {"guarded", "guarded_veto", "fixed", "fixed_veto"}:
                    stop = abs(turn - base.turn)
                break
            if status in (
                "blocked",
                "out_of_reach",
                "anchor_limit",
                "empty",
                "outside",
            ):
                break
        history.append(
            dict(
                turn=turn,
                request_mm=request.tolist(),
                radius_mm=radius,
                tested=tests,
                rectangles=len(space.boxes),
            )
        )
    return choices, history, dict(counts)


def select(choices, base, method):
    if method in ("fixed", "fixed_geometry", "fixed_veto"):
        return None
    guard = method in ("guarded", "guarded_veto")
    eligible_choices = [
        i
        for i, c in enumerate(choices)
        if eligible(method, c.turn, base.turn)
        and (c.guarded if guard else c.inset_mm == 0)
    ]
    return min(
        eligible_choices, key=lambda i: rank(choices[i], base, guard), default=None
    )


def family(scene, point, model, geometry, methods):
    base = original(scene, point, model, geometry)
    choices, history, counts = options(scene, base, point, model, geometry, methods)
    indices = {}
    calls = {}
    for k in methods:
        i = select(choices, base, k)
        candidate = base if i is None else choices[i]
        if k in ("fixed_veto", "guarded_veto") and candidate.error_mm > MM:
            candidate = None
        if candidate and (
            candidate.release.choice != scene.source.choice
            or candidate.release.frames != scene.source.frames
            or candidate.release.proposed is not True
            or not candidate.release.landing.allowed
            or i is not None
            and (
                candidate.error_mm > MM
                or candidate.turn == base.turn
                or base.error_mm <= MM
            )
        ):
            raise ValueError("changed measurement budget, grip or accepted command")
        indices[k] = "fixed" if candidate and i is None else i
        calls[k] = candidate
    return dict(
        fixed=base.record(),
        trigger=base.error_mm > MM,
        options=[c.record() for c in choices],
        counts=counts,
        history=history,
        indices=indices,
    ), calls


def review(scene, q, model, methods=METHODS):
    point = R.marker(q)
    if (
        not methods
        or not set(methods) <= set(METHODS)
        or len(set(methods)) != len(methods)
    ):
        raise ValueError("unsupported wrist method")
    if not scene.bank:
        return {}, dict.fromkeys(methods)
    families = {}
    commands = {}
    for name, group in (("geometry", GEOMETRY), ("camera", CAMERA)):
        selected = tuple(m for m in group if m in methods)
        if selected:
            plan, calls = family(scene, point, model, name == "geometry", selected)
            families[name] = plan
            commands.update(calls)
    return families, commands


def inspect(folder, goal):
    q = R.marker(goal)
    source = folder / "capture.json"
    if source.stat().st_size > 100000:
        raise ValueError("oversize camera metadata")
    raw = source.read_bytes()
    spec = parse(raw)
    arrays = pair_review.read_arrays(
        folder / "frames.npz", spec["sha256"], extended=True
    )
    readers = E.Readers.load()
    scene = E.observe(spec, *arrays, readers)
    families, _ = review(scene, q, readers.model)
    return dict(
        format="free-heading-camera-review-v1",
        scope="offline-diagnostic",
        approval=False,
        orientation_free=True,
        source=spec["source"],
        capture=digest(raw),
        calibration=readers.key,
        profile=E.PROFILE,
        marker_world_mm=q.tolist(),
        grip=recording.describe(scene.source),
        families=families,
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
    result = inspect(a.capture, a.marker_mm)
    print(
        result["grip"]["outcome"],
        {k: v["indices"] for k, v in result["families"].items()},
        recording.save(a.output, canonical(result) + b"\n", a.verify),
    )


if __name__ == "__main__":
    main()
