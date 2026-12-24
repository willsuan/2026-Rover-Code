from dataclasses import replace
import numpy as np
import pytest

pytest.importorskip("cv2")
from trajectory_study.route import Route
from . import runtime as r, choice as q
from .test_refine import survey


def test_runtime_reduces_only_observed_positive_durations():
    samples = np.array(
        [[200, 150, 100, 0, 0, 15, 1], [125, 125, 125, 0, 1, 50, 50]], dtype="i8"
    )
    data = r.summarize(samples)
    assert data["held"] is None
    assert data["retained"]["median_ratio"] == 2.0
    assert data["rerouted"]["median_ratio"] == 1.0
    for k, x in ((0, 0), (3, 2), (5, -1), (6, 1000)):
        bad = samples.copy()
        bad[0, k] = x
        with pytest.raises(ValueError):
            r.summarize(bad)


def test_equivalence_checks_path_timing_and_measurement():
    route = Route(3.0, 0.0, 0.0)
    selected = q.resolve("detour", route, np.zeros(3), survey(), r.SETTINGS)
    assert selected.changed
    assert r.equivalent(selected, replace(selected, candidates=9999))
    assert not r.equivalent(selected, replace(selected, chosen_gap=0.0))
    assert not r.equivalent(selected, replace(selected, knots=None))
    cmd = replace(selected.command, feedforward=selected.command.feedforward * 0.91)
    assert not r.equivalent(selected, replace(selected, command=cmd))


def test_three_planner_paths_on_the_same_stationary_survey():
    pytest.importorskip("_corridor_sweep")
    frame = survey()
    masks = [np.zeros((48, 52), bool), frame.field[0] > 0.05, np.ones((48, 52), bool)]
    cases = [(Route(3.0, 0.0, 0.02), np.zeros(3), frame, x) for x in masks]
    values, signature = r.sample(cases)
    assert len(signature) == 64 and len(values) == 3
    output = r.summarize(values)
    assert all(output[key]["n"] == 1 for key in ("held", "retained", "rerouted"))
