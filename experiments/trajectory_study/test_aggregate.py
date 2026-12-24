from copy import deepcopy

import numpy as np
import pytest

from .planner import Predictors
from .course import course
from .simulate import evaluate
from .trials import ARMS, fingerprint
from .aggregate import verify_record, pairing, describe


def sample():
    run = evaluate(course(839, "dev", 1), "feedback", Predictors())
    row = dict(
        metrics=run.metrics(),
        reason=run.reason,
        hold_tick=run.held_at,
        digest=fingerprint(run),
    )
    return run, row


def test_recompute_scores_check_latch_and_control_period():
    run, valid = sample()
    poses = run.trace.pose
    commands = run.trace.commands
    verify_record(valid, poses, run.target, commands)
    corrupted = deepcopy(valid)
    corrupted["metrics"]["mean_m"] += 0.001
    with pytest.raises(ValueError, match="statistics"):
        verify_record(corrupted, poses, run.target, commands)
    corrupted = deepcopy(valid)
    corrupted["metrics"]["success"] = not valid["metrics"]["success"]
    with pytest.raises(ValueError, match="terminal"):
        verify_record(corrupted, poses, run.target, commands)
    alt = commands.copy()
    alt[13, 0] = 0.32
    with pytest.raises(ValueError, match="between samples"):
        verify_record(valid, poses, run.target, alt)
    with pytest.raises(ValueError, match="hold record"):
        verify_record(
            {**valid, "hold_tick": 2, "reason": "tilt"}, poses, run.target, commands
        )
    before = valid["digest"]
    run.trace.qpos[33, 1] += 1e-7
    assert fingerprint(run) != before


def test_pair_level_comparison_and_camera_isolation():
    _, valid = sample()
    rows = [
        dict(index=i, patches=1, reference={}, arms={k: deepcopy(valid) for k in ARMS})
        for i in range(4)
    ]
    result = describe(rows)
    stat = result["comparisons"]["paired_vs_adaptive"]
    assert stat["drives"] == 4
    assert stat["candidate_minus_reference"]["mean_m"]["interval95"] == [0.0, 0.0]
    other = deepcopy(rows)
    other[3]["arms"]["paired"]["digest"] = "camera_changed"
    pairing(rows, other, "poor_view")
    other[3]["arms"]["adaptive"]["digest"] = "unexpected"
    with pytest.raises(ValueError, match="changed adaptive"):
        pairing(rows, other, "poor_view")
    other[2]["patches"] = 2
    with pytest.raises(ValueError):
        pairing(rows, other, "higher")
    assert np.isfinite(result["arms"]["feedback"]["mean_m"]["mean"])
