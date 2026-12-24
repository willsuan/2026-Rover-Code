"""Tests for the surveyed camera with an independent gravity observation."""

from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest

from rover_replay.camera import RGBD
from rover_replay.clock import Stamp
from rover_replay.horizon import Horizon, LEVEL, Up
from rover_replay.records import canonical
from rover_replay import virtual_survey, mount
from rover_replay.records import parse
from perception.post_observation import Camera


def example():
    return parse(
        virtual_survey.generate(
            Camera(640, 400, 552.0, 552.0, 319.5, 199.5),
            mount.PoseFit(LEVEL, np.array([0.28, 0.06, 0.87])),
            serial="fixture",
            calibration="demo",
            seed=5863,
        )
    )


@pytest.fixture(scope="module")
def fixture():
    lens = Horizon(canonical(example()), 0.42)
    _, x = np.indices((400, 640))
    gray = (x % 256).astype("u1")
    depth = np.full(gray.shape, 1.5, "f4")
    raw = RGBD(
        Stamp(4, 1200, 1), Stamp(4, 1203, 1), 1, "demo", lens.rig.camera, gray, depth
    )
    return lens, raw


def test_identity_and_invalid_range(fixture):
    lens, raw = fixture
    depth = raw.depth.copy()
    depth[35:40, 40:59] = np.nan
    depth[200:260, 80:150] = 0.0
    raw = replace(raw, depth=depth)
    up = Up(Stamp(4, 1199, 1), (0.0, 0.0, 9.81))
    out = lens.level(raw, "fixture", up, now=1215, epoch=4)
    assert np.isnan(out.image.depth[37, 50]) and np.isnan(out.image.depth[233, 110])
    assert out.optical_origin.x == pytest.approx(0.28, abs=0.003)
    assert out.height_m == pytest.approx(1.29, abs=0.003)
    assert out.up_stamp == up.stamp
    assert out.image.calibration == lens.rig.calibration != raw.calibration
    assert out.image.stamp == raw.stamp and out.image.depth_stamp == raw.depth_stamp
    assert out.image.seq == raw.seq
    assert np.nanmedian(out.image.depth) == pytest.approx(1.5, abs=0.001)


def test_inclination_preserves_a_world_plane_and_leaves_edges_empty(fixture):
    lens, frame = fixture
    roll, pitch = 0.11, -0.16
    c, s = np.cos(roll), np.sin(roll)
    cr = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    c, s = np.cos(pitch), np.sin(pitch)
    cp = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    tilt = cp @ cr
    readout = Up(Stamp(4, 1202, 1), tuple(map(float, 9.807 * tilt[2])))
    np.testing.assert_allclose(readout.horizontal(), tilt, atol=1.0e-12)
    # Render an independent infinite plane 2.4 m in front of the lens in
    # the level frame. Constant depth is correct only AFTER the warp.
    x, y = np.meshgrid(
        (np.arange(640) - 319.5) / 552.0, (np.arange(400) - 199.5) / 552.0
    )
    directions = np.stack([x, y, np.ones_like(x)], axis=-1) @ (tilt @ lens.rotation).T
    z = 2.4 / directions[:, :, 0]
    assert np.max(abs(z - 2.4)) > 0.10
    data = lens.level(replace(frame, depth=z), "fixture", readout, now=1210, epoch=4)
    assert np.isnan(data.image.depth).mean() > 0.1
    assert np.isfinite(data.image.depth).mean() > 0.40
    assert np.nanmax(abs(data.image.depth - 2.4)) < 1.0e-6
    assert np.linalg.norm(LEVEL.T @ tilt @ lens.rotation - np.eye(3)) > 0.1
    np.testing.assert_allclose(
        [data.optical_origin.x, data.optical_origin.y, data.height_m - 0.42],
        tilt @ lens.offset,
        atol=1.0e-12,
    )


def test_non_base_or_unreviewable_survey_rejected():
    survey = example()
    with pytest.raises(ValueError, match="mount_review"):
        Horizon(canonical(dict(survey, reference="arm_base")), 0.42)
    for row in survey["groups"][-6:]:
        row["axial_m"] = [None] * len(row["points_m"])
    with pytest.raises(ValueError, match="mount_review"):
        Horizon(canonical(survey), 0.42)


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_epoch",
        "future",
        "stale",
        "clock",
        "skew",
        "tilt",
        "acceleration",
        "nan",
        "serial",
        "revision",
        "shape",
        "depth",
        "seq",
    ],
)
def test_unpaired_or_unusable_gravity_stops_the_observation(fixture, fault):
    lens, frame = fixture
    serial = "fixture"
    stamp = Stamp(4, 1200, 1)
    g = (0.0, 0.0, 9.81)
    if fault == "wrong_epoch":
        stamp = Stamp(5, 1200)
    if fault == "future":
        stamp = Stamp(4, 1211)
    if fault == "stale":
        stamp = Stamp(4, 1011, 1)
    if fault == "clock":
        frame = replace(frame, depth_stamp=Stamp(4, 1200, 2))
    if fault == "skew":
        stamp = Stamp(4, 1191, 1)
    if fault == "tilt":
        g = (5.0, 0.0, 8.4)
    if fault == "acceleration":
        g = (0.0, 0.0, 10.2)
    if fault == "nan":
        g = (np.nan, 0.0, 9.81)
    if fault == "serial":
        serial = "fixture-2"
    if fault == "revision":
        frame = replace(frame, calibration="unknown")
    if fault == "shape":
        frame = replace(frame, gray=frame.gray.T)
    if fault == "depth":
        frame = replace(frame, depth=frame.depth.astype("u2"))
    if fault == "seq":
        frame = replace(frame, seq=True)
    with pytest.raises(ValueError):
        lens.level(frame, serial, Up(stamp, g), now=1210, epoch=4)
