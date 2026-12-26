"""Test independent procedural sites and hidden-camera geometry labels."""

import numpy as np
import pytest

from . import memory, quality, quarry, rays, render, synthetic
from .test_filter import models
from .test_geometry import plane


def reliability():
    p = {k: np.zeros(shape, np.float32) for k, shape in quality.SHAPES.items()}
    p["spread"].fill(1)
    p["b3"][:] = [4, 0.2]
    return quality.Model(p)


def test_disjoint_procedural_sites_and_geometry_labels():
    seeds = synthetic.TRAIN + synthetic.DEV + synthetic.TEST + (quarry.DEMO,)
    assert len(set(seeds)) == len(seeds)
    with pytest.raises(ValueError, match="development site"):
        synthetic.examples(synthetic.TEST[0])
    with pytest.raises(ValueError, match="development site"):
        synthetic.examples(quarry.DEMO)
    actual = quality.good(
        np.array([10.0, 10, 3, 10, 20, 0]),
        np.array([0.0, 11, 3.4, 11.1, 21.5, 0]),
    )
    assert actual.tolist() == [False, True, False, False, False, False]


def test_numeric_support_model():
    params = reliability()
    saved = dict(domain="quarry", columns=list(rays.INPUT), geometry=params.export())
    model = quality.Model.load(saved)
    x = np.zeros((4, len(rays.INPUT)), np.float32)
    x[:, quality.D] = 5
    est = model.predict(x)
    assert np.all(est.probability > 0.95)
    np.testing.assert_allclose(est.disparity, 5 + 0.75 * np.tanh(0.2))
    saved["geometry"]["b3"].append(0)
    with pytest.raises(ValueError, match="parameters"):
        quality.Model.load(saved)
    with pytest.raises(ValueError, match="supervision"):
        quality.Model.load(dict(saved, domain="recorded"))


def test_visibility_and_reliability_are_separate():
    previous, current = plane(), plane(3)
    history = memory.update(previous, None)
    forecast = render.form(history, current.left, models())
    estimated = reliability().image(previous, current.left, forecast.step)
    assert np.array_equal(forecast.seen, estimated.probability > 0)
    truth = np.full_like(estimated.disparity, 12)
    truth[:32] = 0
    metrics = synthetic.geometry_metrics(forecast, estimated, truth)
    assert metrics["sky"] > 0.15
    assert metrics["bad"] >= metrics["sky"]
    assert metrics["accepted"] == forecast.seen.mean()
    assert metrics["accepted_bad"] == metrics["bad"]
    assert metrics["fused_mae"] < 0.1
