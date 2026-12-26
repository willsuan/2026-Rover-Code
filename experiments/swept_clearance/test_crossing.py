"""Post-drive evidence distinguishes opposite sides and sub-frame gaps."""

import numpy as np
import pytest

pytest.importorskip("drive_review")
from . import crossing


def test_tire_cylinder_projection_checks_side_and_interval():
    centers = np.array([[-1.0, -0.02, 0.14], [0.0, 0.33, 0.14], [1.0, 0.03, 0.14]])
    forward = np.tile([1.0, 0.0], (3, 1))

    def check(axis, name="tire_left"):
        return crossing.tire(
            name,
            centers,
            np.tile(axis, (3, 1)),
            [0.14, 0.045],
            np.array([0.15, 0.23, 0.10]),
            forward,
            [0, 2, 4],
        )

    upright = check([0, 1, 0])
    assert upright["crossed"]
    assert upright["first_ms"] == upright["last_ms"] == 2
    assert upright["side_gap_m"] == pytest.approx(0.055)
    tilted = check([0, 0.8, 0.6])
    assert tilted["side_gap_m"] == pytest.approx(0.33 - 0.8 * 0.045 - 0.6 * 0.14 - 0.23)
    assert check([0, 1, 0], "tire_right")["side_gap_m"] < 0
    centers[-1, 0] = 0.05
    assert not check([0, 1, 0])["crossed"]
    centers[:, 0] = -0.5
    assert check([0, 1, 0])["side_gap_m"] is None


def test_measured_shaft_minimum_between_display_frames():
    times = np.arange(11)[None] * 2
    segments = np.tile([[-0.2, 0.18, 0.11], [0.2, 0.18, 0.11]], (11, 2, 1, 1))
    segments[4, 1, :, 1] = 0.10
    result = crossing.links(
        segments,
        ["front", "rear"],
        0.025,
        np.array([0.0, 0.0, 0.05]),
        np.array([0.1, 0.1, 0.05]),
        times,
    )
    assert result["component"] == "rear" and result["ms"] == 8
    assert result["gap_m"] == pytest.approx(-0.015)
    assert result["min_per_tick_m"] == [-0.015]
    assert result["shaft_point_m"][2] == pytest.approx(0.085)
    assert result["box_point_m"][2] == pytest.approx(0.10)


def test_road_and_rotating_body_can_demonstrate_different_margins():
    centers = np.array([[-1.0, 0.45, 0.14], [0.29, 0.45, 0.14], [1.0, 0.45, 0.14]])
    c, s = np.cos(0.3), np.sin(0.3)
    axis = np.tile([-s, c, 0], (3, 1))

    def margin(direction):
        return crossing.tire(
            "rear_left",
            centers,
            axis,
            [0.14, 0.045],
            np.array([0.2, 0.28, 0.06]),
            np.tile(direction, (3, 1)),
            [0, 2, 4],
        )

    body = margin([c, s])
    road = margin([1, 0])
    assert body["crossed"] and road["crossed"]
    assert body["side_gap_m"] < 0
    assert road["side_gap_m"] == pytest.approx(0.45 - 0.28 - 0.14 * s - 0.045 * c)
