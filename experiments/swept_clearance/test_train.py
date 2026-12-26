"""Compact calibration examples and pairing constraints."""

import numpy as np

from . import model, train


def test_only_closest_detection_gets_the_training_label():
    exact = np.array([0.7, 0.1, 0.9, 0.3, 0.11])
    candidates = [
        (exact + 0.04, "other"),
        (exact + 0.01, "nearest"),
        (exact + 1.0, "far"),
    ]
    labels = list(train.paired_blocks(candidates, [exact]))
    assert len(labels) == 1 and labels[0][0] == "nearest"
    np.testing.assert_allclose(labels[0][1], -0.01)


def test_bounded_fit_and_dimensions():
    rng = np.random.default_rng(983339)
    x = rng.uniform(-1.0, 1.0, (40, model.MORPHOLOGY))
    x[:, 0] = 1.0
    y = np.broadcast_to([0.02, -0.01, 0.0, 0.0, 0.007], (40, 5)).copy()
    y[0] += 1.0
    fit = train.fit_edges(x, y)
    assert fit.shape == (model.MORPHOLOGY, 5)
    assert abs(fit[0, -1] - 0.007) < 0.002
    v = train.fit_tracking(x[:, : model.MOTION], np.zeros((40, 97, 2)))
    assert v.shape == (model.MOTION, 97, 2)
    assert not v.any()
