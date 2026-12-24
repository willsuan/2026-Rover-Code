from dataclasses import replace

import numpy as np
import pytest

from .motion import body_increments, integrate, nominal, sides
from .response import Population, design
from .observations import Data, History, Query, Targets, TRACK, RADIUS
from .scores import errors, describe, paired


def fixture(count=80, seed=37):
    # Unknown, fixed gain and scrub for each drive. No training example
    # appears in queries made with another random seed.
    rng = np.random.default_rng(seed)
    wheel = rng.uniform(0.72, 1.12, (count, 1, 2))
    turn = rng.uniform(0.4, 1.1, (count, 1))

    def observe(u):
        achieved = wheel * u
        rate = (achieved[:, :, 1] - achieved[:, :, 0]) * turn / TRACK
        twist = np.stack([achieved.mean(2), np.zeros_like(rate), rate], axis=-1)
        return np.repeat(achieved / RADIUS, 3, axis=2), twist

    history = rng.uniform(-0.8, 0.8, (count, 20, 2))
    plan = rng.uniform(-0.8, 0.8, (count, 30, 2))
    plan[:, 20:] = 0
    past_rates, past = observe(history)
    h = History(history, past_rates, past[:, :, 2])
    rates, actual = observe(plan)
    masks = np.zeros((count, 30), bool)
    y = Targets(integrate(actual), actual, rates, np.zeros((count, 30)), masks, masks)
    return Data(Query(h, plan), y, "generated", "fit")


def test_invert_each_motion_step_and_keep_turns():
    gen = np.random.default_rng(82)
    v = gen.uniform(-5, 5, (32, 30, 3))
    v[0, :, 2] = 4
    v[1, :, 2] = 1e-10
    v[2, :, 2] = 0
    path = integrate(v)
    assert path[0, -1, 2] > np.pi * 3
    np.testing.assert_allclose(body_increments(path), v, atol=3e-14)
    np.testing.assert_array_equal(
        design(np.arange(8).reshape(1, 4, 2), 2),
        [[[2, 3, 0, 1], [4, 5, 2, 3], [6, 7, 4, 5]]],
    )
    path[0, 0, 2] = np.pi
    with pytest.raises(ValueError, match="heading"):
        body_increments(path)


def test_shared_variation_learned_and_transferred_without_evaluation_labels():
    train = fixture()
    evaluation = replace(fixture(count=64, seed=23), split="test")
    with pytest.raises(ValueError, match="fit"):
        Population.fit(evaluation)
    # This analytic case has no sensor noise or unmodeled terrain.
    m = Population.fit(train, lags=1, rank=10, ridge=0.001)
    prior = m.predict(evaluation.query, adapt=False)
    full = m.predict(evaluation.query)
    actual = evaluation.target.path
    static = errors(prior.path, actual)
    dynamic = errors(full.path, actual)
    assert dynamic["position_m"].mean() < 0.02 * static["position_m"].mean()
    assert dynamic["yaw_rad"].mean() < 0.02 * static["yaw_rad"].mean()
    assert dynamic["runout_error_m"].max() < 1e-12
    assert np.max(np.abs(prior.context)) == 0
    d = describe(dynamic)
    assert d["position_m"]["n"] == 64
    p = paired(dynamic, static, samples=200)
    assert p["candidate_minus_reference"]["position_m"]["interval95"][1] < 0.0
    assert p == paired(dynamic, static, samples=200)
    assert nominal(evaluation.query).shape == actual.shape


def test_plan_prefix_equilibrium_and_mirror():
    m = Population.fit(fixture())
    q = fixture(24, 882).query
    p = m.predict(q)
    short = m.predict(Query(q.history, q.plan[:, :9]))
    np.testing.assert_allclose(p.path[:, :9], short.path, atol=1e-12)
    other = m.predict(q.mirrored())
    np.testing.assert_allclose(p.path * [1, -1, -1], other.path, atol=1e-9)
    stopped = History(
        np.zeros_like(q.history.actions),
        np.zeros_like(q.history.encoder),
        np.zeros_like(q.history.gyro),
    )
    assert not m.predict(Query(stopped, q.plan * 0)).path.any()
    assert not m.predict(Query(stopped, q.plan)).context.any()


def test_reuse_history_across_counterfactual_actions():
    m = Population.fit(fixture())
    q = fixture(12, 11).query
    common = q.history.take([0])
    adapted = m.condition(common)
    many = adapted.predict(q.plan)
    common.actions[:] = 0
    one = q.history.take([0])
    assert adapted.context.shape == (1, 24)
    for i in range(12):
        expected = m.predict(Query(one, q.plan[i : i + 1]))
        np.testing.assert_allclose(expected.path[0], many.path[i], atol=1e-13)
    with pytest.raises(ValueError):
        m.condition(q.history).predict(q.plan[:2])
    with pytest.raises(ValueError):
        adapted.predict(q.plan * 5)


def test_no_side_channel_from_one_outlier():
    c = fixture()
    q = c.query
    h = q.history
    old = sides(h.encoder)
    h.encoder[:, :, 2] = 19
    np.testing.assert_allclose(old, sides(h.encoder))
    with pytest.raises(ValueError):
        sides(h.encoder[:, :, 1:])


def test_invalid_training_or_metrics():
    data = fixture()
    for settings in (dict(rank=1000), dict(lags=0), dict(ridge=0)):
        with pytest.raises(ValueError):
            Population.fit(data, **settings)
    model = Population.fit(data)
    with pytest.raises(ValueError):
        replace(model, noise=np.zeros(3)).validate()
    with pytest.raises(ValueError):
        model.predict(data.query, strength=float("inf"))
    with pytest.raises(ValueError):
        paired(dict(a=np.zeros(8)), dict(b=np.zeros(8)))
    with pytest.raises(ValueError):
        errors(data.target.path, np.zeros((3, 4, 5)))
