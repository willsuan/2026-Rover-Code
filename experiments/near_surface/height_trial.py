"""Sensitivity of the virtual gripper to moving two vertical setpoints together."""

from __future__ import annotations

from dataclasses import replace, asdict
import math
import numpy as np

from grip_depth import guard_trial, placement
from grip_depth.contact import DESTINATION
from grasp_revisit import trial as T, archive as previous
from rover_replay.records import digest, canonical
from . import transfer as baseline, sites

HEIGHT = 0.00175
CHANGED = {"raised": "color", "raised_search": "color_search"}
METHODS = (*sites.METHODS, *CHANGED)


def vertical(item, d, delta=HEIGHT):
    """Change the planner targets, preserving all physical geometry and scoring."""
    if delta not in (0.0, HEIGHT) or item.label != "pick" or not d.proposed:
        raise ValueError("unavailable height trial")
    seed, style = item.seed, item.style
    truth = T.scene.make(seed, "pick", style)[1]
    center, yaw = guard_trial.locate(
        T.scene.calibration(seed, style), truth.center, truth.axis
    )
    blocks = T.barriers.physical(center, yaw, item.obstacles())
    pick = d.choice.pick
    r = pick.chosen
    turn = d.landing.turn_rad
    offset = tuple(
        a + b
        for a, b in zip(
            placement.adjustment(pick, turn), d.landing.offset_m, strict=True
        )
    )
    if r.point[2] != DESTINATION[2]:
        raise ValueError("different nominal grip height")
    # Match the original material draws in guard_trial.simulate. No measured
    # pose, reference table surface or simulated object moves up with the offset.
    rng = np.random.default_rng(seed + 1763)
    kg = float(rng.uniform(0.145, 0.222))
    mu = float(rng.uniform(0.58, 1.0))
    try:
        return guard_trial.transfer(
            seed,
            center,
            yaw,
            truth.width_m,
            kg,
            mu,
            (*r.point[:2], r.point[2] + delta),
            math.remainder(r.angle, math.pi),
            (*DESTINATION[:2], DESTINATION[2] + delta),
            speed=True,
            stabilize=True,
            stand=0.108,
            placement_offset=offset,
            blocks=blocks,
            turn=turn,
            effort_n=9.2,
            detail=True,
        )
    except ValueError as exc:
        if str(exc) not in ("outside_fixture", "bench_bounds", "blocked_fixture"):
            raise
        return dict(outcome="abstained", reason=str(exc))


def simulate(item, decisions):
    """Run each distinct nominal and raised action once. No negatives move."""
    if tuple(decisions) != sites.METHODS:
        raise ValueError("incomplete nominal comparison")
    canonical_motion = {
        k: replace(d, landing=replace(d.landing, tested=1, obstacles=0))
        if d.proposed
        else d
        for k, d in decisions.items()
    }
    records = T.score(item, canonical_motion, profile=previous.PROFILE)
    outcomes = {}
    for k, d in decisions.items():
        base = records[k]
        action = baseline.action(d)
        outcomes[k] = dict(
            proposed=d.proposed,
            frames=d.frames,
            outcome=d.reason,
            proposal=base["proposal"],
            site=digest(canonical(asdict(d.choice.pick))) if action else None,
            selected=base["selected"],
            wrong_tool=base["wrong_tool"],
            landing_xy=list(action[1]) if action else None,
            turn_rad=action[2] if action else None,
            delta_m=0.0,
            **{
                key: base.get(key)
                for key in (
                    "transfer",
                    "verified",
                    "mechanical",
                    "visible",
                    "physical",
                    "witness",
                    "reason",
                    "witness_reason",
                    "obstacle_hit",
                    "unintended_contact",
                    "error_m",
                    "load_nm",
                    "peak_n",
                    "evidence",
                )
            },
            lost=base.get("reason") == "lost_grip",
        )
    cache = {}
    for k, source in CHANGED.items():
        d = decisions[source]
        base = outcomes[source]
        row = dict(base, delta_m=HEIGHT)
        outcomes[k] = row
        if item.label != "pick" or not d.proposed:
            continue
        action = baseline.action(d)
        if action not in cache:
            trace = vertical(item, d)
            ledger = T.inspect(trace, previous.PROFILE) if trace.get("inputs") else None
            cache[action] = (trace, ledger)
        trace, ledger = cache[action]
        row.update(
            transfer=digest(canonical(trace)),
            physical=trace["outcome"],
            reason=trace["reason"],
            mechanical=ledger is not None,
            witness=ledger["phase"] if ledger else None,
            witness_reason=ledger["reason"] if ledger else None,
            evidence=digest(canonical(ledger)) if ledger else None,
            unintended_contact=trace.get("unintended_contact", False),
            obstacle_hit=trace.get("obstacle_hit"),
            lost=trace.get("reason") == "lost_grip",
            error_m=trace.get("final_error_m"),
            load_nm=trace.get("peak_roll_nm"),
            peak_n=trace.get("peak_jaw_n"),
            verified=bool(
                ledger
                and base["visible"]
                and ledger["phase"] == "verified"
                and trace["outcome"] == "verified"
                and trace.get("unintended_contact") is False
            ),
        )
    return outcomes
