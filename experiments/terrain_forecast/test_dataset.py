from dataclasses import replace

import numpy as np
import pytest

from rover_dynamics.observations import History
from .dataset import Cases, construct, project, Driving
from .linear import Correction, gate
from .sensor import SHAPE


class Motion:
    """Pure kinematic stub that accepts only the exposed query."""

    def condition(self, history):
        self.history = history
        history.validate()
        return self

    def predict(self, plan):
        from types import SimpleNamespace
        from rover_dynamics.motion import integrate

        v, w = plan.mean(-1), plan[:, :, 1] - plan[:, :, 0]
        twist = np.stack([v, np.zeros_like(v), w], axis=-1)
        return SimpleNamespace(path=integrate(twist), twist=twist, measured=twist)


def fixture(n=14):
    from rover_dynamics.motion import integrate

    rng = np.random.default_rng(132)
    sensors = rng.uniform(0, 0.12, (n, 3, 20, 6, 5, 3, 2)).astype("f4")
    sensors[..., 1] = 0.9
    sensors[:, 0, :, :, :, :, 0] = 0
    sensors = sensors.reshape(-1, 20, 6, 5, 3, 2)
    motion = rng.uniform(-0.55, 0.55, (n, 20, 8)).astype("f4").repeat(3, axis=0)
    baseline = integrate(motion[:, :, 2:5]).astype("f4")
    x = Driving(sensors, motion, baseline, np.ones(len(motion), bool))
    y = motion[:, :, 2:5].copy()
    y[:, :, 0] -= np.maximum(0, sensors[:, :, :, 2, :, 0] - 0.009).mean((2, 3))
    path = integrate(y).astype("f4")
    return Cases(
        x,
        path,
        np.zeros_like(y[:, :, 0]),
        np.zeros_like(y[:, :, 0]),
        n,
        1,
        "fit",
        "test",
        "stub",
    )


def test_unknown_input_cannot_see_labels_or_trigger_terrain_update():
    batch = dict(
        past=np.zeros((2, 20, 2)),
        encoder=np.zeros((2, 20, 6)),
        gyro=np.zeros((2, 20)),
        plans=np.full((2, 1, 20, 2), 0.65),
        disparity=np.zeros((2, 3, *SHAPE), dtype="<u2"),
        path=np.zeros((2, 3, 1, 20, 3)),
        tilt=np.zeros((2, 3, 1, 20)),
        touch=np.zeros((2, 3, 1, 20)),
    )
    first = project(Motion(), batch)
    batch["path"].fill(75)
    second = project(Motion(), batch)
    for key in ("dynamics", "sensors", "baseline", "observed"):
        np.testing.assert_array_equal(first[key], second[key])
    assert not first["observed"].any() and not first["sensors"].any()
    assert first["baseline"][0, -1, 0] == pytest.approx(1.3)
    with pytest.raises(ValueError):
        construct(
            Motion(),
            History(batch["past"], batch["encoder"], batch["gyro"]),
            batch["plans"][:1],
            batch["disparity"],
        )


def test_linear_competitors_are_causal_and_missing_data_is_visible():
    d = fixture()
    ordinary = Correction.fit(d, vision=False)
    visual = Correction.fit(d)
    np.testing.assert_array_equal(np.ptp(d.grouped(ordinary.predict(d.x)), axis=1), 0)
    assert np.max(np.ptp(d.grouped(visual.predict(d.x)), axis=1)) > 0.01
    unknown = replace(d.x, sensors=d.x.sensors * 0, observed=~d.x.observed)
    assert not gate(unknown).any()
    np.testing.assert_array_equal(visual.predict(unknown), d.x.baseline)
    change = d.x.sensors.copy()
    change[:, 10:] = 0
    actual = visual.predict(replace(d.x, sensors=change))
    np.testing.assert_allclose(actual[:, :10], visual.predict(d.x)[:, :10], atol=1e-10)
    with pytest.raises(ValueError):
        Correction.fit(replace(d, split="test"))
    with pytest.raises(ValueError):
        Correction.fit(replace(d, x=unknown))
    with pytest.raises(ValueError):
        replace(d.x, observed=unknown.observed).validate()
    with pytest.raises(ValueError):
        d.grouped(d.path[:-1])
