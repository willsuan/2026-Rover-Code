"""Camera feedback must remain causal across loss, restart and held motion."""

from dataclasses import asdict, replace

import cv2
import numpy as np
import pytest
from trajectory_study import route
from visual_motion import scene
from . import simulate as S, policy as Q, archive as A, audit, score


@pytest.fixture(scope="module")
def case():
    cv2.setNumThreads(1)
    bank = S.setup()
    recipe = A.spec("combined", "identified", None, pilot=True, native=False)
    row, data = A.produce(recipe, bank, None, 0)
    return recipe, row, {k: x[0] for k, x in data.items()}, bank.settings


def query(at=0):
    r = route.Route(2.8, 0.1, -0.03)
    return (
        r.target(at, np.zeros(3)),
        np.zeros((at, 2)),
        np.zeros((at, 3)),
        None if at == 0 else np.zeros((20, 2), "f4"),
    )


@pytest.mark.parametrize("method", ["local", "camera", "fixed", "identified"])
def test_coast(method):
    goal, u, v, last = query(70)
    action = Q.decision(method, goal, u, v, last)
    assert action.candidates == (1 if method in Q.SIMPLE else 48)
    assert np.max(abs(action.requests)) <= route.MAX_SPEED + 1e-6
    assert not action.requests[2:].any()


def test_no_future_or_invalid_measurements():
    goal, u, v, last = query(2)
    with pytest.raises(ValueError):
        Q.decision("camera", goal, u, v, None)
    with pytest.raises(ValueError):
        Q.decision("identified", goal, np.zeros((3, 2)), np.zeros((3, 3)), last)
    with pytest.raises(ValueError):
        Q.decision("blind", goal, u, v, last)
    with pytest.raises(ValueError):
        Q.decision("fixed", goal, u, v, last, network=object())
    v[1, 1] = np.nan
    with pytest.raises(ValueError):
        Q.decision("identified", goal, u, v, last)


def test_arbitrary_remote_past_does_not_reach_response():
    goal, u, v, last = query(40)
    first = Q.decision("identified", goal, u, v, last)
    u[:20] = 0.8
    v[:20] = 0.3
    second = Q.decision("identified", goal, u, v, last)
    assert np.array_equal(first.requests, second.requests)
    assert np.array_equal(first.predicted, second.predicted)
    v[-1, 0] = 0.35
    third = Q.decision("identified", goal, u, v, last)
    assert not np.array_equal(first.predicted, third.predicted)


def test_inputs_hold_appearance_and_inertial_randomness():
    c, optic = S.course(A.PILOT, "combined", 0)
    assert len(optic.lost) == 8
    for p in ("restored", "bands", "soft"):
        d, other = S.course(A.PILOT, p, 0)
        assert asdict(c.route) == asdict(d.route)
        assert c.motor == d.motor
        assert d.ground == c.ground
        assert other.seed == optic.seed
        assert other.exposure.mount == d.camera == c.camera
        assert other.lost == (() if p == "restored" else optic.lost)


def test_no_wheel_or_fix_leaks_to_camera():
    c, opt, start, noise = S.scenario(A.PILOT, "test", 0, S.setup())
    assert not start.proposal.held
    first = S.drive(c, opt, start, noise, "camera")
    poses = c.poses.copy()
    poses[1:] = 1e6
    poisoned = replace(c, sensors=np.full_like(c.sensors, np.nan), poses=poses)
    alt = S.departure.survey(poisoned, S.setup(), "simple", "ignored")
    second = S.drive(poisoned, opt, alt, noise, "camera")
    assert np.array_equal(
        first.run.physical.trace.commands, second.run.physical.trace.commands
    )
    assert np.array_equal(first.evidence["feedback"], second.evidence["feedback"])
    assert first.views == second.views and first.views != scene.identify([])


def test_held_departure_has_no_offers():
    c, opt, start, noise = S.scenario(A.PILOT, "test", 0, S.setup())
    c = replace(c, outages=np.ones_like(c.outages))
    hold = S.departure.survey(c, S.setup(), "simple", "no-camera")
    assert hold.proposal.held
    trial = S.drive(c, opt, hold, noise, "camera")
    assert trial.views == scene.identify([])
    assert trial.run.summary()["declined"]
    assert not trial.run.physical.trace.commands.any()
    assert trial.evidence["offers"].tobytes().hex() == scene.identify([])


def test_replay_complete_drive(case):
    recipe, row, x, cfg = case
    values, diag, _ = score.arrival(recipe, "identified", row, x, cfg)
    assert not values["declined"] and diag["missing"] >= 9
    assert audit.inspect("identified", row, x, None, cfg.taper) == (36, 36)
    assert "rates" not in x and "encoder" not in x
    # Neither true pose nor forces reach the action audit.
    without_truth = {k: v for k, v in x.items() if k in A.FIELDS or k == "commands"}
    assert audit.inspect("identified", row, without_truth, None, cfg.taper) == (36, 36)


@pytest.mark.parametrize(
    "key", ["feedback", "gyro", "commands", "offers", "predictions", "motion", "up"]
)
def test_reject_changed_history(case, key):
    _, row, x, cfg = case
    changed = {**x, key: x[key].copy()}
    changed[key].flat[0] += 1
    with pytest.raises(ValueError):
        audit.inspect("identified", row, changed, None, cfg.taper)


def test_reject_hidden_camera(case):
    recipe, row, x, cfg = case
    j = row["lost"][0]
    altered = {**x, "quality": x["quality"].copy()}
    altered["quality"][j, 0] = 2
    with pytest.raises(ValueError, match="outage"):
        score.arrival(recipe, "identified", row, altered, cfg)


def test_false_pose_and_impact(case):
    recipe, row, x, cfg = case
    for key in ("feedback", "peak"):
        changed = {**x, key: x[key].copy()}
        changed[key].flat[0] += 200
        with pytest.raises(ValueError):
            score.arrival(recipe, "identified", row, changed, cfg)
