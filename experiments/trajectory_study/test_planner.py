from dataclasses import replace

import numpy as np
import pytest

from rover_dynamics.observations import History, DT
from .route import Route, Gains, MOVING, Observation, reference_plan, local, MAX_SPEED
from .planner import Search, Predictors, select, objective, paths, interpolation, KNOTS


def observation(at=0):
    h = History(np.zeros((1, 20, 2)), np.zeros((1, 20, 6)), np.zeros((1, 20)))
    r = Route(2.8, -0.27, 0.13)
    current = r.sample(at)[0] + [0.015, 0.05, -0.02]
    return Observation(h, r.target(at, current))


def test_analytic_velocity_and_terminal_stop():
    route = Route(2.9, 0.31, 0.14)
    t = np.arange(1, MOVING)
    x, rates = route.sample(t)
    delta = (route.sample(t + 1e-4)[0] - route.sample(t - 1e-4)[0]) / (2e-4 * DT)
    np.testing.assert_allclose(
        np.linalg.norm(delta[:, :2], axis=1), rates[:, 0], atol=1e-8
    )
    np.testing.assert_allclose(delta[:, 2], rates[:, 1], atol=1e-8)
    np.testing.assert_allclose(np.arctan2(delta[:, 1], delta[:, 0]), x[:, 2], atol=1e-7)
    end, v = route.sample(MOVING + 10)
    np.testing.assert_allclose(end, [2.9, 0.31, 0], atol=1e-8)
    np.testing.assert_allclose(v, [0, 0], atol=1e-8)
    a = observation(MOVING - 2)
    np.testing.assert_array_equal(reference_plan(a.goal, Gains())[2:], 0)
    with pytest.raises(ValueError):
        route.target(5, np.zeros(3))


def test_frame_and_action_constraints():
    pose = np.array([0.0, 2.0, np.pi / 2])
    target = np.array([[0.0, 3.0, np.pi / 2], [-1.0, 3.0, -1.5 * np.pi]])
    np.testing.assert_allclose(local(target, pose), [[1, 0, 0], [1, 1, 0]], atol=1e-10)
    assert np.allclose(interpolation()[list(KNOTS)], np.eye(len(KNOTS)))
    for at in (0, 22, 64, 70):
        query = observation(at)
        best = select("kinematic", query, Predictors(), 382)
        assert best.candidates == 48 and best.requests.shape == (20, 2)
        assert abs(best.requests).max() <= MAX_SPEED + 1e-6
        feedback = select("feedback", query, Predictors(), 57)
        baseline = feedback.requests[None]
        assert (
            best.objective
            <= objective(query, baseline, paths(baseline), Search())[0] + 1e-12
        )
        assert not best.requests[MOVING - at :].any()
        np.testing.assert_allclose(
            best.predicted, paths(best.requests[None])[0], atol=1e-9
        )
    with pytest.raises(ValueError):
        select("kinematic", observation(), Predictors(), 7, previous=np.zeros((19, 2)))
    with pytest.raises(ValueError):
        Search(elites=20)
    with pytest.raises(ValueError):
        Gains(heading=-1)


def test_identical_inputs_repeat_and_no_silent_predictor_substitution():
    q = observation(28)
    a = select("kinematic", q, Predictors(), 9)
    b = select("kinematic", q, Predictors(), 9)
    np.testing.assert_array_equal(a.requests, b.requests)
    assert a.objective == b.objective
    with pytest.raises(ValueError):
        select("adaptive", q, Predictors(), 9)
    with pytest.raises(ValueError):
        select(
            "feedback", replace(q, goal=replace(q.goal, interval=23)), Predictors(), 9
        )
    with pytest.raises(ValueError):
        select("feedback", replace(q, history=q.history.take([0, 0])), Predictors(), 9)


def test_exact_local_least_squares_and_common_baseline():
    from .planner import residuals

    for at in (0, 12, 44, 70):
        obs = observation(at)
        prev = select("feedback", obs, Predictors(), 24)
        cfg = Search(method="least_squares")
        answer = select(
            "kinematic", obs, Predictors(), 101, previous=prev.requests, search=cfg
        )
        reference = select(
            "kinematic", obs, Predictors(), 787, previous=prev.requests, search=cfg
        )
        assert answer.candidates == 48
        np.testing.assert_array_equal(answer.requests, reference.requests)
        plan = prev.requests[None]
        assert answer.objective <= objective(obs, plan, paths(plan), cfg)[0] + 1e-12
        u = answer.requests[None]
        r = residuals(obs, u, paths(u), cfg)
        assert np.sum(r * r) == pytest.approx(answer.objective, abs=1e-10)
        assert abs(u).max() <= MAX_SPEED + 1e-6
        assert not u[:, MOVING - at :].any()
    with pytest.raises(ValueError):
        Search(method="least_squares", candidates=32)
    with pytest.raises(ValueError):
        Search(method="least_squares", step=float("nan"))


def test_tracking_residual_has_the_prescribed_physical_weights():
    obs = observation(12)
    p = reference_plan(obs.goal, Gains())[None]
    prior = obs.history.actions[:, -1:]
    delta = np.diff(p, axis=1, prepend=prior)
    cfg = Search(smooth=0.25, yaw=0.5, terminal=0.25)
    # Exact reference except for 0.2 rad heading error at every point.
    predicted = obs.goal.path[None, 1:].copy()
    predicted[:, :, 2] += 0.2
    expected = cfg.smooth * np.sum(delta * delta) + cfg.yaw * 0.2**2 * (
        1 + cfg.terminal
    )
    assert objective(obs, p, predicted, cfg)[0] == pytest.approx(expected)
