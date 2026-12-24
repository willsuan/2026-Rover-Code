import numpy as np
import pytest

from .actuator import Actuator
from .dataset import DT, Query, STEPS, Windows
from .kinematics import Reference, fit, integrate, response, validate


def fixture(n=60):
    rng = np.random.default_rng(19)
    q = Query(rng.uniform(-3, 3, (n, 4, 2)).repeat(10, 1), rng.normal(size=(n, 2)))
    reference = Reference(
        1, 2, 0.15, False, np.array([[0.16, 0, 0.02], [0.01, 0, 0.6]])
    )
    path = np.zeros((n, 41, 3))
    path[:, 1:] = reference.predict(q)
    act = Actuator(1, 0.1, 5, 3, True)
    return Windows("test", np.arange(n), q, act.predict(q), path)


def test_analytic_constant_arc_and_stationary():
    command = np.tile([2.0, 0.0, np.pi / 4], (1, STEPS, 1))
    assert np.allclose(integrate(command)[0, -1], [8 / np.pi, 8 / np.pi, np.pi / 2])
    command[0, :, 2] = 0
    assert np.allclose(integrate(command)[0, -1], [4, 0, 0])
    command.fill(0)
    assert not integrate(command).any()


def test_delayed_first_order_exact_distance():
    q = Query(np.ones((1, 40, 2)), np.zeros((1, 2)))
    profiles = response(q, 3, 0.2)
    x = (STEPS - 3) * DT
    assert not profiles[:, :3].any()
    np.testing.assert_allclose(profiles.sum(1) * DT, x - 0.2 * (1 - np.exp(-x / 0.2)))


def test_slew_and_pair_limit():
    q = Query(np.tile([12.0, -6.0], (1, 40, 1)), np.zeros((1, 2)))
    rates = Actuator(2, 0.02, 5.0, 4.0, True).predict(q)
    assert np.allclose(rates[0, :3], 0)
    assert np.max(np.abs(np.diff(rates, axis=1))) <= 0.25
    assert np.allclose(rates[0, -1], [4.0, -2.0])


def test_recovers_heldout_kinematics():
    data = fixture(90)
    train, test = data.take(slice(60)), data.take(slice(60, None))
    model = fit(train)
    assert model.delay == 2 and model.tau == 0.15
    assert np.max(abs(model.predict(test.query)[:, -1] - test.target)) < 0.001


@pytest.mark.parametrize("kind", ["direct", "lag", "polynomial", "bounded"])
def test_prefix_causality(kind):
    data = fixture()
    r = fit(data, kind)
    before = r.predict(data.query)
    data.query.commands[:, 23:] *= -1
    after = r.predict(data.query)
    assert np.allclose(before[:, :23], after[:, :23])
    assert np.linalg.norm(before[:, -1] - after[:, -1]) > 0.1


def test_bad_inputs():
    with pytest.raises(ValueError):
        validate(Query(np.zeros((1, 40, 2)), np.zeros((2, 2))))
    data = fixture()
    data.query.commands[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        fit(data)
