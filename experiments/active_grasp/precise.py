"""Evaluate leverage and possible release corrections for a single observed grip."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path

import cv2 as cv
import numpy as np
from grasp_revisit import recording as R
from grip_depth import clearance, pair_review, placement
from grip_depth.contact import DESTINATION
from grip_search import choose as B
from rover_replay.records import canonical, digest, parse

from . import bundles, confirm, policy, tail

MIN_LEVER = -0.024
CONTROL = ("baseline", "corroborated", "all_sites")
METHODS = (*CONTROL, "fixed_anchor", "lever", "constant", "placed")


def shift_point(point, axis, s):
    return (point[0] + s * axis[0], point[1] + s * axis[1], point[2])


def axis(angle):
    return np.array([math.cos(angle), math.sin(angle)])


def envelope(points, extra, d, measured):
    """Retain the original obstacle set and add background at both bounds."""
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or extra.ndim != 2
        or extra.shape[1] != 2
        or not np.isfinite(points).all()
        or not np.isfinite(extra).all()
    ):
        raise ValueError("invalid placement evidence")
    p = d.choice.pick
    a = axis(p.chosen.angle)
    candidates = []
    obstacles = [extra]
    for shift in (0.0, measured.lo, measured.hi):
        anchor = replace(p.anchor, point=shift_point(p.anchor.point, a, shift))
        alt = replace(p, anchor=anchor)
        candidates.append((shift, alt))
        obstacles.append(placement.background(points, alt))
    return candidates, np.concatenate(obstacles)


def corrected(d, correction, poses, obstacles):
    """Try smaller corrections at the original release heading and site.

    Each hypothesized object center has a corresponding lever relative to
    the same grasp. The hand position stays identical across hypotheses.
    Require zero extra displacement in the original footprint checker.
    """
    if (
        not math.isfinite(correction)
        or abs(correction) > 0.04
        or not d.proposed
        or len(poses) != 3
        or poses[0] != (0.0, d.choice.pick)
        or not np.isfinite(obstacles).all()
    ):
        raise ValueError("invalid release correction")
    landing = d.landing
    p = d.choice.pick
    turn = landing.turn_rad
    a = axis(p.chosen.angle + turn)
    base = placement.adjustment(p, turn)
    for scale in (1.0, 0.75, 0.5, 0.25):
        offset = np.asarray(landing.offset_m) - a * correction * scale
        if np.linalg.norm(offset) > 0.020 or np.linalg.norm(base + offset) > 0.039:
            continue
        for delta, alt in poses:
            center = np.array(DESTINATION)
            center[:2] += offset + a * delta
            attempt = placement.orientation(obstacles, alt, center, turn, 0)
            if not attempt.allowed or attempt.offset_m != (0.0, 0.0):
                break
        else:
            return replace(
                d, landing=replace(landing, offset_m=tuple(map(float, offset)))
            )
    return d


def balance(d, estimate):
    if not d.proposed:
        return d
    shift = B.shift(d.choice.pick)
    if estimate is None:
        return d if shift >= 0 else B.decline(d, "tail_support")
    return d if shift - estimate.hi >= MIN_LEVER else B.decline(d, "leverage")


def prior(spec, rgb, z, b, cut):
    """Compute only the nine-frame all-sites control if a revisit was requested."""
    p = policy.inspect(spec, rgb, z, b.readers, b.model, b.limits, only="stationary")
    d = p.decisions["stationary"]
    views = window(spec, rgb, z, d) if d.proposed else None
    score = None
    if d.frames == 9 and d.proposed:
        score = confirm.measure(*views, {"d": d})["d"]
    selected = confirm.verdict(d, score, "corroborated", cut)
    return selected, views if selected.proposed else None


def window(spec, rgb, z, d):
    record = R.prepare(spec, rgb, z)
    n = d.frames
    return record.initial if n == 5 else record.final, rgb[:, :n], z[:, :n]


@dataclass(frozen=True)
class Plan:
    choices: dict
    eyes: dict
    estimates: dict

    def __post_init__(self):
        source = self.choices["all_sites"]
        lever = self.choices["lever"]
        for k, d in self.choices.items():
            if d.frames != source.frames:
                raise ValueError("different budget")
            if k in ("lever", "fixed_anchor") and d.proposed and d != source:
                raise ValueError("new grip")
            if k in ("placed", "constant") and (
                d.choice != lever.choice
                or d.proposed != lever.proposed
                or d.proposed
                and d.landing.turn_rad != lever.landing.turn_rad
            ):
                raise ValueError("changed contact or heading")


def inspect(spec, rgb, z, b, cut, offsets, *, full=False):
    confirm.validate(cut)
    if set(offsets) != set(tail.METHODS):
        raise ValueError("missing axial calibration")
    if full:
        previous = confirm.inspect(spec, rgb, z, b, cut)
        values = {k: previous.decisions[k] for k in CONTROL}
        origin = values["all_sites"]
        views = window(spec, rgb, z, origin) if origin.proposed else None
    else:
        source, views = prior(spec, rgb, z, b, cut)
        values = {"all_sites": source}
    source = values["all_sites"]
    eyes = {}
    estimates = {}
    if source.proposed:
        pair, color, depth = views
        eyes = tail.observe(pair, color, depth, source.choice.pick, b.model)
        estimates = {k: offsets[k].apply(v) for k, v in eyes.items()}
    estimate = estimates.get("learned")
    values["fixed_anchor"] = balance(source, estimates.get("anchor"))
    d = values["lever"] = balance(source, estimate)
    values["constant"] = values["placed"] = d
    if (
        d.proposed
        and estimate is not None
        and abs(estimate.center_m) <= 0.040
        and estimate.radius_m <= 0.012
    ):
        cloud = clearance.cloud(pair)
        extra = b.readers[2].observe(pair, color, depth).obstacles("color")
        poses, obstacles = envelope(cloud, extra, d, estimate)
        values["placed"] = corrected(d, estimate.center_m, poses, obstacles)
        values["constant"] = corrected(
            d, estimates["anchor"].center_m, poses, obstacles
        )
    return Plan(values, eyes, estimates)


def main():
    from . import tail_fit

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("thresholds", type=Path)
    p.add_argument("calibration", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    cut, key = confirm.limits(a.thresholds)
    offsets, identity = tail_fit.load(a.calibration, key)
    path = a.capture / "capture.json"
    if path.stat().st_size > 100000:
        raise ValueError("capture metadata size")
    raw = path.read_bytes()
    spec = parse(raw)
    rgb, z = pair_review.read_arrays(
        a.capture / "frames.npz", spec["sha256"], extended=True
    )
    result = inspect(spec, rgb, z, bundles.load(), cut, offsets)
    doc = dict(
        format="measured-tail-review-v1",
        scope="offline-diagnostic",
        approval=False,
        input=digest(raw),
        calibration=identity,
        source=spec["source"],
        decisions={k: R.describe(v) for k, v in result.choices.items()},
        eyes=result.eyes,
        estimates={k: asdict(v) if v else None for k, v in result.estimates.items()},
        adjusted=result.choices["placed"] != result.choices["lever"],
    )
    print(
        R.save(a.output, canonical(doc) + b"\n", a.verify),
        doc["decisions"]["placed"]["outcome"],
    )


if __name__ == "__main__":
    main()
