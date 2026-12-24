from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from rover_dynamics.observations import Query, History
from .test_signals import fixture
from .evaluate import assess, calibrate, counts
from .predict import Detector, Panel, shape
from .evidence import fit_filter, Checks, statistics, channels
from .signals import PRIMARY, observe, Perturbations


def models():
    f = fixture(160)
    draw = Perturbations.draw(160, 70)
    kernel = fit_filter(observe(f, draw, "healthy"))
    stats = np.vstack(
        [statistics(channels(observe(f, draw, k), kernel)) for k in PRIMARY]
    )
    checks = Checks.fit(stats, np.repeat(np.arange(5), 160))
    output = {}
    for k in ("pointwise", "temporal", "hard"):
        name = "pointwise" if k == "pointwise" else "temporal"
        state = {key: np.zeros(s, np.float32) for key, s in shape(8, name).items()}
        output[k] = Panel(kernel, checks, Detector(name, 8, state), k)
    return output


class Kinematic:
    def predict(self, q):
        return SimpleNamespace(path=np.zeros((len(q.plan), 20, 3)))


def test_truth_perturbation_leaves_decisions_and_thresholds_alone():
    networks = models()
    normal = replace(fixture(128, seed=48), partition="calibration")
    bounds, _ = calibrate(normal, networks)
    p = replace(fixture(24, seed=59), fingerprint="unlabelled", partition="test")
    h = History(p.actions, p.rates[:, 5::5, :6], p.rates[:, 5::5, 6])
    q = Query(h, np.zeros((24, 20, 2)))
    truth = SimpleNamespace(
        query=q,
        manifest=p.fingerprint,
        split=p.partition,
        target=SimpleNamespace(path=np.zeros((len(q.plan), 20, 3))),
    )
    a, first = assess(p, truth, Kinematic(), networks, bounds)
    truth.target.path.fill(0.3)
    truth.query.plan.fill(0.4)
    b, second = assess(p, truth, Kinematic(), networks, bounds)
    assert a["by_condition"]["late"]["position_m"] == 0
    assert b["by_condition"]["late"]["position_m"] > 0.3
    assert a["primary"] == b["primary"]
    assert a["temporal_vs"] == b["temporal_vs"]
    for k, v in first.items():
        if not k.endswith(("_position_m", "_yaw_rad")):
            np.testing.assert_array_equal(v, second[k])
    with pytest.raises(ValueError):
        calibrate(p, networks)
    with pytest.raises(ValueError):
        assess(replace(p, fingerprint="wrong"), truth, Kinematic(), networks, bounds)


def test_empty_strata_and_no_survivors_remain_visible():
    flag = np.ones(10, bool)
    x = counts(flag, ~flag, np.ones(10), np.ones(10))
    assert x["alerts"] == 10
    assert x["moving"] == dict(n=0, mean=None)
    assert x["unflagged_position_m"] == dict(n=0, mean=None)
    with pytest.raises(ValueError):
        counts(flag, ~flag, np.ones(11), np.ones(10))
