"""Probe sparse-versus-dense comparisons without evaluating any terrain."""

from types import SimpleNamespace

import numpy as np
import pytest

from ...patches.match import Sites
from .. import compare, scan
from . import METHODS, cart, reference


def test_selection_and_label_bias_are_separate():
    d = np.full((10, 10), 15, np.float32)
    mapped = scan.Projection(np.arange(100).reshape(d.shape), d)
    values = np.linspace(0, 1, 100)
    scores = dict.fromkeys(METHODS, values)
    masks = dict.fromkeys(METHODS, compare.retained(values, 70))
    masks["all"] = np.ones(100, bool)
    view = SimpleNamespace(mapped=mapped, scores=scores, masks=masks)
    truth = d.copy()
    truth[:2] = 11
    labels = Sites(
        np.arange(90, 100), np.full(10, 12, np.float32), np.arange(10) % 2 == 0, 10
    )
    result = reference.score(view, truth, labels, 4211, 16)
    assert result["full"]["fixed"]["all"]["wrong"] == 20
    assert result["main_truth"]["fixed"]["all"]["wrong"] == 0
    assert result["main_proxy"]["fixed"]["all"]["wrong"] == 10
    for key, n in (("main", 10), ("strict", 5)):
        assert all(
            result[key + "_" + method]["count"] == n for method in reference.SOURCES
        )


def test_reference_requires_both_direction_and_magnitude_on_each_screen():
    def subset(a, b):
        return dict(count=100, fixed=dict(prior=dict(bad=a), view=dict(bad=b)))

    data = dict(full=subset(0.1, 0.05))
    for group in cart.GROUPS:
        data[group + "_proxy"] = subset(0.1, 0.05)
    complete = dict(measurements=data)
    sites = dict.fromkeys(reference.TERRAIN, complete)
    assert reference.decision(sites, complete)["use_proxy"]
    data["strict_proxy"] = subset(0.08, 0.02)
    check = reference.decision(sites, complete)
    assert check["screens"]["strict"]["pooled_direction"]
    assert not check["use_proxy"]
    data["strict_proxy"] = subset(0.05, 0.1)
    check = reference.decision(sites, complete)
    assert check["screens"]["strict"]["matching_direction"] == 0
    with pytest.raises(ValueError, match="incomplete"):
        reference.decision({}, complete)
