"""Mechanical evaluator of a frozen stationary perception and placement decision."""

from __future__ import annotations
from dataclasses import dataclass, asdict
import io
import math
import numpy as np
from rover_replay.manip_exchange import inspect
from rover_replay.records import digest, canonical, Profile, natural
from grip_depth import barriers, head_data, scene, pair_review, guard_trial
from . import recording

SHIFTS = ("thin", "low")
WRONG = (*head_data.TRAIN_TOOLS, *head_data.HELD_TOOLS)


@dataclass(frozen=True)
class Scene:
    seed: int
    case: str
    style: str
    label: str = "pick"

    def __post_init__(self):
        natural(self.seed, 1, 2**31)
        if (
            self.case not in (*barriers.CASES, *SHIFTS)
            or self.style not in scene.DISTORTIONS
            or self.label not in ("pick", *WRONG)
        ):
            raise ValueError("unknown synthetic transfer")

    def obstacles(self):
        if self.case in barriers.CASES:
            return barriers.layout(self.seed, self.case)
        # Two independent size shifts, both inside the mechanical fixture.
        rng = np.random.default_rng([self.seed, 16272])
        sign = rng.choice([-1.0, 1.0])
        if self.case == "thin":
            width = rng.uniform(0.005, 0.009)
            length = rng.uniform(0.005, 0.012)
            height = rng.uniform(0.016, 0.038)
        else:
            width = rng.uniform(0.013, 0.026)
            length = rng.uniform(0.020, 0.040)
            height = rng.uniform(0.006, 0.015)
        along = rng.uniform(-0.031, 0.037)
        inner = rng.uniform(0.022, 0.035)
        return (
            (
                float(along),
                float(sign * (inner + width / 2)),
                float(length),
                float(width),
                float(height),
            ),
        )

    def images(self):
        spec, payload = pair_review.encoded_fixture(
            self.seed,
            self.style,
            self.label,
            False,
            barriers=self.obstacles(),
            extended=True,
        )
        return dict(spec, first_ms=90), payload


def use(spec, payload, models):
    if digest(payload) != spec["sha256"]:
        raise ValueError("changed input")
    with np.load(io.BytesIO(payload), allow_pickle=False) as images:
        rec = recording.prepare(spec, images["rgb"], images["depth"])
    return rec.missing, recording.compare(rec, models)


def simulate(item, pick, landing, *, effort=9.2):
    """Only the scorer may query the reference pose, material and obstacle list."""
    if item.label != "pick" or not landing.allowed:
        raise ValueError("invalid simulated transfer")
    seed, style = item.seed, item.style
    truth = scene.make(seed, "pick", style)[1]
    origin, yaw = guard_trial.locate(
        scene.calibration(seed, style), truth.center, truth.axis
    )
    obs = barriers.physical(origin, yaw, item.obstacles())
    return guard_trial.simulate(
        seed,
        style,
        truth,
        pick,
        blocks=obs,
        adjust=landing.offset_m,
        turn=landing.turn_rad,
        effort_n=effort,
        detail=True,
    )


def score(item, decisions, *, profile=None):
    profile = Profile.read() if profile is None else profile
    masks = {}
    cache = {}
    rows = {}
    for name, d in decisions.items():
        selected = d.choice.pick is not None
        row = recording.describe(d)
        row.update(
            selected=selected,
            visible=None,
            mechanical=False,
            verified=False,
            wrong_tool=selected and item.label != "pick",
            unintended_contact=False,
        )
        rows[name] = row
        if item.label != "pick" or not d.proposed:
            continue
        candidate = d.choice.pick
        reading = candidate.chosen
        i = reading.index
        if i not in masks:
            _, masks[i] = scene.sequence(
                item.seed,
                item.label,
                item.style,
                look=head_data.LOOKS[i],
                sample=1 + i * 8,
                count=1,
                barriers=item.obstacles(),
            )
        visible = masks[i].hit(reading.pixel)
        key = (candidate, d.landing)
        if key not in cache:
            trial = simulate(item, candidate, d.landing)
            evidence = inspect(trial, profile) if trial.get("inputs") else None
            cache[key] = (trial, evidence)
        result, ledger = cache[key]
        diff = np.subtract(reading.point[:2], candidate.anchor.point[:2])
        row.update(
            visible=bool(visible),
            mechanical=ledger is not None,
            transfer=digest(canonical(result)),
            physical=result["outcome"],
            reason=result["reason"],
            shift_m=float(
                diff[0] * math.cos(reading.angle) + diff[1] * math.sin(reading.angle)
            ),
            unintended_contact=result.get("unintended_contact", False),
            obstacle_hit=result.get("obstacle_hit"),
            error_m=result.get("final_error_m"),
            load_nm=result.get("peak_roll_nm"),
            peak_n=result.get("peak_jaw_n"),
            turn_rad=d.landing.turn_rad,
        )
        if ledger is not None:
            row.update(
                witness=ledger["phase"],
                witness_reason=ledger["reason"],
                evidence=digest(canonical(ledger)),
                verified=bool(
                    visible
                    and ledger["phase"] == "verified"
                    and result["outcome"] == "verified"
                    and result.get("unintended_contact") is False
                ),
            )
    return rows


def run(item, models, profile=None):
    spec, raw = item.images()
    missing, plan = use(spec, raw, models)
    rows = score(item, plan, profile=profile)
    return dict(
        scene=asdict(item),
        capture=digest(canonical(spec)),
        missing=missing,
        outcomes=rows,
    )
