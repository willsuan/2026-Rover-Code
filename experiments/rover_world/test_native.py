"""Exercise compiled prediction without external data or a training install."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from .context import Context
from .dataset import Query
from .native import Compact
from .predict import Model, rollout, shapes
from .test_kinematics import fixture

cpp = pytest.importorskip("_rover_motion")
NAME = "husky_tile"


@pytest.fixture(scope="module")
def model():
    c = replace(Context.fit(fixture()), name=NAME)
    gen = np.random.default_rng(1712)
    weights = {
        k: gen.normal(0.0, 0.12, size=v).astype("f4") for k, v in shapes(32).items()
    }
    return Model({NAME: c}, weights, "fixture", {"width": 32})


@pytest.mark.parametrize("rational", [False, True])
def test_native_all_steps_and_encoder_units(model, rational):
    d = fixture(128)
    c = model.context[NAME]
    n = Compact(model, rational=rational)
    assert model.identity == n.identity
    rng = np.random.default_rng(3)
    for q in [
        d.query,
        Query(d.query.commands[..., ::-1], d.query.initial[..., ::-1]),
        Query(
            rng.normal(0, 3, (512, 40, 2)),
            rng.normal(0, 3, (512, 2)),
        ),
        Query(np.zeros((1, 40, 2)), np.zeros((1, 2))),
    ]:
        expected, wheels = rollout(model.state, c.prepare(q))
        path, speeds = n.rollout(NAME, q)
        np.testing.assert_allclose(path, expected, atol=4e-6, rtol=1e-6)
        np.testing.assert_allclose(
            speeds, wheels.astype(float) * c.nominal.scale, atol=6e-6, rtol=2e-6
        )
    assert not speeds.any() and not path.any()


@pytest.mark.parametrize("rational", [False, True])
def test_causal_immutable_independent(model, rational):
    detached = replace(model, state={k: v.copy() for k, v in model.state.items()})
    n = Compact(detached, rational=rational)
    q = fixture(18).query
    path = n.predict(NAME, q)
    for parameter in detached.state.values():
        parameter.fill(0)
    assert np.array_equal(path, n.predict(NAME, q))
    fork = Query(q.commands.copy(), q.initial.copy())
    fork.commands[:, 16:] *= -1
    future = n.predict(NAME, fork)
    assert np.array_equal(path[:, :16], future[:, :16])
    assert not np.array_equal(path[:, 16:], future[:, 16:])
    with ThreadPoolExecutor(max_workers=3) as pool:
        mixed = list(pool.map(lambda p: n.predict(NAME, p), [q, fork] * 6))
    for got, expected in zip(mixed, [path, future] * 6, strict=True):
        assert np.array_equal(got, expected)


def test_rejects_invalid_data_and_shape(model):
    n = Compact(model)
    q = fixture(5).query
    for bad in [
        Query(q.commands[:, :39], q.initial),
        Query(q.commands, q.initial[0]),
        Query(q.commands[:0], q.initial[:0]),
        Query(q.commands.astype(int), q.initial),
        Query(q.commands, q.initial[:1]),
        Query(q.commands * 101, q.initial),
        Query(q.commands, q.initial * np.nan),
        Query(np.zeros((4097, 40, 2)), np.zeros((4097, 2))),
    ]:
        with pytest.raises(ValueError):
            n.predict(NAME, bad)
    with pytest.raises(KeyError):
        n.predict("wrong", q)
    with pytest.raises(TypeError):
        n.engines[NAME].rollout(q.initial, q.commands.astype("f4"))


def test_strict_parameter_checks(model):
    for w in (31, 64):
        with pytest.raises(ValueError, match="width"):
            Compact(replace(model, recipe={"width": w}))
    c = model.context[NAME]
    for bad in [
        replace(c, name="other"),
        replace(c, turn=np.nan),
        replace(c, bounded=replace(c.bounded, delay=40)),
        replace(c, nominal=replace(c.nominal, coefficients=np.ones((3, 9)))),
    ]:
        with pytest.raises(ValueError):
            Compact(replace(model, context={NAME: bad}))
    for bad in [
        np.zeros(32, dtype="f8"),
        np.zeros(33, dtype="f4"),
        np.full(32, np.inf, dtype="f4"),
        np.zeros(64, dtype="f4")[::2],
    ]:
        with pytest.raises(ValueError):
            Compact(replace(model, state={**model.state, "initial.bias": bad}))
    with pytest.raises(ValueError):
        cpp.Standard(model.state, c, -1)


def test_measures_balanced_engines_and_detects_units(model):
    from .benchmark import measure, parity, summarize

    d = fixture(7)
    queries = {NAME: d.query}
    fast = Compact(model, rational=True)
    ok = parity(model, {"fast": fast}, queries)
    assert ok[NAME]["windows"] == 7
    assert ok[NAME]["maxima"]["fast"]["wheel_radps"] < 2e-5
    times, order = measure(
        {"ref": model, "fast": fast}, queries, repeats=5, seed=91, sizes=(1, 4)
    )
    assert times.shape == (2, 5, 2) and (times > 0).all()
    assert (np.sort(order, axis=2) == [0, 1]).all()
    assert summarize(np.array([2000000, 4000000]))["p50_ms"] == 3

    class WrongUnits:
        def rollout(self, name, q):
            pose, wheels = fast.rollout(name, q)
            return pose, 60 * wheels / (2 * np.pi)

    with pytest.raises(ValueError, match="discrepancy"):
        parity(model, {"error": WrongUnits()}, queries)
