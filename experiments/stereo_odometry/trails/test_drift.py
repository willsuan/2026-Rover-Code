"""Separating range, unregistered shape, heading and prefix error."""

import numpy as np
import pytest

from . import drift
from .measure import Chain


def test_chord_frame():
    values = drift.components(np.array([2, 6, 3]), np.array([0, 4, 2]))
    assert values["along_m"] == 2 and values["left_m"] == -2 and values["up_m"] == 1
    assert values["bearing_deg"] == pytest.approx(-18.4349488)
    assert drift.components(np.ones(3), np.zeros(3))["bearing_deg"] is None


def test_rotated_line_length_identical_but_heading_invalid():
    truth = np.stack([np.arange(24), np.zeros(24), np.zeros(24)], 1)
    rotated = truth[:, [1, 0, 2]]
    steps = np.arange(len(truth))
    tracks = dict(a=Chain(truth, steps * 0), b=Chain(rotated, steps * 0))
    bends = drift.bends(steps, truth, tracks, 4)
    assert bends["paired"] == 16 and bends["absolute_deg"]["b"]["max"] == 0
    bearing = drift.direction(steps, truth, tracks, np.eye(3), 4)
    assert bearing["paired"] == 20 and bearing["absolute_deg"]["b"][
        "median"
    ] == pytest.approx(90)
    launch = drift.launch(steps, truth, tracks, np.eye(3))
    assert launch["complete"] and launch["estimates"]["b"]["left_m"] == pytest.approx(
        23
    )


def test_turn_and_reset():
    x = np.arange(30)
    truth = np.stack([np.minimum(10, x), np.maximum(0, x - 10), 0 * x], 1)
    straight = np.stack([x, x * 0, x * 0], 1)
    tracks = dict(a=Chain(truth, 0 * x), b=Chain(straight, x >= 17))
    bends = drift.bends(x, truth, tracks, 5)
    assert bends["possible"] == 20 and bends["paired"] == 10
    assert bends["absolute_deg"]["b"]["max"] == pytest.approx(90)
    p = drift.launch(x, truth, tracks, np.eye(3))
    assert p["steps"] == 16 and not p["complete"]
    result = drift.direction(x, truth, tracks, np.eye(3), 5)
    assert result["prefix_windows"] == 12 and result["paired"] == 12
    assert drift.direction(x, truth, tracks, np.eye(3), 20)["absolute_deg"]["a"] is None


def test_refuse_too_little_motion():
    x = np.arange(12)
    truth = np.zeros((12, 3))
    tracks = dict(a=Chain(truth, 0 * x))
    assert drift.bends(x, truth, tracks, 1)["paired"] == 0
    assert drift.bends(x, truth, tracks, 50)["absolute_deg"]["a"] is None
    assert drift.direction(x, truth, tracks, np.eye(3), 3)["paired"] == 0
