"""Fixed grasp, common history and deployment feature contracts."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from active_grasp import precise, tail
from grasp_revisit.policy import Inspection
from grip_depth.active import Choice, Pick, Reading
from grip_depth.placement import Landing
from . import candidates as C, trial


def grasp():
    anchor = Reading(0, (0.50, 0.05, 0.276), 0.0, 1.0, (60, 60))
    pick = Pick(
        anchor, replace(anchor, point=(0.516, 0.05, 0.276), pixel=(65, 60)), 2.0
    )
    return Inspection(
        9,
        Choice(pick, "observed"),
        Landing(True, (0.0, 0.0), 0, 1, 0.5),
        "observed",
        "clearance",
        1,
    )


def test_release_bank_checks_bounds_and_static_grasp():
    d = grasp()
    estimate = tail.Offset(0.006, 0.002)
    poses, obs = precise.envelope(np.empty((0, 3)), np.empty((0, 2)), d, estimate)
    options = C.options(d, estimate, poses, obs)
    assert len(options) == C.K
    assert all(v.choice == d.choice for v in options)
    assert all(
        C.admissible(d, np.array(x.landing.offset_m), poses, obs) for x in options
    )
    collision = np.array([C.DESTINATION[:2]])
    assert C.options(d, estimate, poses, collision) == (d,)
    assert not C.admissible(d, np.array([0.024, 0]), poses, obs)
    assert not C.admissible(d, np.zeros(2), poses[:1], obs)
    with pytest.raises(ValueError, match="different grasp"):
        C.Proposal(
            d,
            (d, replace(options[1], frames=5)),
            np.zeros(C.IMAGE),
            np.zeros(C.STATE),
            np.zeros((C.K, 4)),
        )


def test_telemetry_excludes_pose_and_future_samples():
    trace = [
        [
            i * 20,
            action,
            0.5,
            0.10,
            0.3,
            0.51,
            0.12,
            0.29,
            0.02,
            0.019,
            0.06,
            0.001,
            1.6,
        ]
        for i, action in enumerate(
            ("identify", "close", "raising", "lift", "retain", "depart", "travel")
        )
    ]
    control = [dict(ms=r[0], left_n=9.1, right_n=9.3, trim_m=0.002) for r in trace[1:]]
    first = trial.prefix(dict(departed=True, trace=trace, jaw_feedback=control))
    observed = C.telemetry(first)
    assert observed.shape == C.HISTORY
    changed = deepcopy(trace)
    for p in changed:
        p[2:8] = [1.0, -2.0, 1.4] * 2
        p[10:13] = [0.999, 0.8, 19.1]
    changed[-1][9:13] = [0.015, 0.9, 0.012, 0.2]
    control[-1]["left_n"] += 10.0
    assert np.array_equal(
        C.telemetry(
            trial.prefix(dict(departed=True, trace=changed, jaw_feedback=control))
        ),
        observed,
    )
    control[1]["left_n"] += 1.0
    assert not np.array_equal(
        C.telemetry(
            trial.prefix(dict(departed=True, trace=changed, jaw_feedback=control))
        ),
        observed,
    )
    with pytest.raises(ValueError):
        trial.prefix(dict(departed=True, trace=trace, jaw_feedback=control[1:]))
    with pytest.raises(ValueError, match="common lift"):
        C.telemetry(trace)


def test_no_early_failure_is_an_alternative():
    row = dict(
        prefix=None,
        candidates=3,
        scene=dict(label="pick"),
        wrong_tool=False,
        proposal=dict(proposed=True),
        rollouts=[
            dict(
                mechanical=True,
                witness="w",
                unintended_contact=False,
                obstacle_hit=None,
                verified=False,
                xy_mm=None,
                lost=True,
                departed=False,
                turn=0.0,
                landing=[0.0, 0.0],
            )
        ],
    )
    mask, labels = trial.targets(row)
    assert not mask.any() and not labels.any()
    with pytest.raises(ValueError, match="incomplete"):
        trial.targets(dict(row, prefix="0" * 64))


def test_a_changed_lift_is_never_scored(monkeypatch):
    item = trial.fixture("fit", 0, True)
    source = grasp()
    bank = SimpleNamespace(source=source, bank=(source, source))
    sight = SimpleNamespace(hit=lambda p: True)
    monkeypatch.setattr(trial.T.scene, "sequence", lambda *a, **kw: (None, sight))
    outputs = iter(
        (
            dict(inputs=[1], marker="a"),
            dict(inputs=[1], marker="b"),
        )
    )
    monkeypatch.setattr(trial, "launch", lambda *a: (next(outputs), None))
    monkeypatch.setattr(trial, "prefix", lambda v: [v["marker"]])
    monkeypatch.setattr(trial, "outcome", lambda *a: {})
    with pytest.raises(ValueError, match="different lift"):
        trial.execute(item, bank)
    assert trial.execute(trial.fixture("negative", 0, True), bank) == ([], [])


def test_trajectory_interpolates_known_controller_phases():
    from . import trajectory as F

    trace = [
        [ms, tag, 0, 0, 0, ms * 0.001, 0, 1.0]
        for ms, tag in (
            (100, "depart"),
            (1280, "arrive"),
            (2000, "lower"),
            (2200, "release"),
            (2400, "verify"),
        )
    ]
    q = F.measurement(trace)
    assert len(q["ms"]) == F.N == len(q["path_m"])
    assert q["ms"][F.STEPS.index("travel_50")] == 600
    assert q["ms"][F.STEPS.index("lowering_50")] == 1530
    assert np.allclose(np.array(q["path_m"])[:, 0], np.array(q["ms"]) / 1000)
    with pytest.raises(ValueError):
        F.measurement(trace[:-1])


def test_explicit_partitions():
    seen = set()
    for pilot in (True, False):
        for k, n in trial.SIZES.items():
            cases = [trial.fixture(k, i, pilot) for i in range(12 if pilot else n)]
            assert not seen & {x.seed for x in cases}
            seen.update(x.seed for x in cases)
            if k == "appearance":
                assert not {"holes", "clear"} & {x.style for x in cases}
            if k == "negative":
                assert all(x.label != "pick" for x in cases)
    assert len(seen) == sum(trial.SIZES.values()) + 12 * len(trial.SIZES)
