"""Audit pairing, agreement on parked evidence and immutable inputs."""

from dataclasses import replace

import numpy as np
import pytest

from corridor_study import choice, paths
from rover_replay.records import digest

from . import capture, drive, score


def test_fresh_combined_and_stress_sets_are_disjoint():
    training = {seed for _, seed, _ in capture.DEVELOPMENT.values()}
    fresh = {seed for _, seed, _ in drive.CONDITIONS.values()}
    assert len(fresh) == len(drive.CONDITIONS)
    assert not fresh & training
    assert sum(drive.CONDITIONS[k][2] for k in drive.PRIMARY) == 1024
    assert sum(n for _, _, n in drive.CONDITIONS.values()) == 1408
    assert all(drive.CONDITIONS[k][0] == "combined" for k in drive.PRIMARY)


def test_reuse_requires_the_same_timed_reference_and_rates():
    course = paths.Route(2.85, 0.1, 0.1)
    curve = paths.geometry(course, np.array([[0.09, 0.22, 0.15]]))
    plan = paths.schedule(curve, 0)
    key = drive.reference_key(plan)
    assert key == drive.reference_key(replace(plan, poses=plan.poses.copy()))
    assert key != drive.reference_key(course)
    interrupted = replace(plan, feedforward=np.zeros_like(plan.feedforward))
    assert key != drive.reference_key(interrupted)
    assert drive.reference_key(None) != key


def test_mismatched_parked_evidence_cannot_enter_the_score():
    plan = choice.Proposal(
        None, "route_unobserved", 0, 1, None, None, None, None, None, 0
    )
    evidence = dict(pair=np.zeros((2, 120, 192), "u1"), origin=np.zeros(3))
    summary = dict(
        declined=True,
        rerouted=False,
        knots_m=None,
        raised_cells=0,
        clearance_m=None,
        nominal_m=None,
        eligible=0,
        candidates=1,
        coverage=None,
        demand_m=None,
        hold_reason=plan.reason,
    )
    row = dict(
        arms={drive.previous.METHOD: dict(summary=summary)},
        first=digest(evidence["pair"].tobytes()),
        sweep=None,
    )
    raw = {k: a.copy() for k, a in evidence.items()}
    score.check_route(plan, evidence, None, row, raw)
    raw["pair"][0, 0, 0] = 1
    with pytest.raises(ValueError, match="changed survey"):
        score.check_route(plan, evidence, None, row, raw)
    raw["pair"][0, 0, 0] = 0
    with pytest.raises(ValueError, match="changed survey"):
        score.check_route(
            replace(plan, reason="other_reason"), evidence, None, row, raw
        )
