"""The stateful reader must implement the same function as the batched gate."""

from __future__ import annotations

import sys
import subprocess

import numpy as np
import pytest

from . import evidence as E, fusion as F, online as R, scene as C
from .test_fusion import panel, make, local


def model(name):
    if name in F.NETWORKS:
        return make(name)
    if name == "constant":
        return F.Model(name, {m: np.array([0.6], np.float32) for m in E.MODES})
    return None


@pytest.mark.parametrize("layout", E.MODES)
@pytest.mark.parametrize("name", F.METHODS)
def test_stream_once_and_agreement(layout, name):
    view = panel().view(layout)
    b = E.encode(view, local())
    gate = model(name)
    expected = F.geometry(name, b, view) if gate is None else gate(b)
    track = R.Reader(layout, name, gate)
    poses = []
    speeds = []
    for j in range(b.omega.shape[1]):
        out = track.feed(
            j + 1,
            tuple(view.rates.u[0, j].tolist()),
            tuple(view.rates.wheels[0, j].tolist()),
            float(b.omega[0, j]),
            view.images[0, j],
            view.quality[0, j],
        )
        speeds.append(out.velocity)
        poses.append((out.pose.x, out.pose.y, out.pose.yaw))
        assert out.missing == (6 <= j < 12)
        assert out.block == j + 1
        if gate and name in F.NETWORKS:
            np.testing.assert_allclose(out.weights, expected.weights[0, j], atol=3.0e-6)
            assert out.scale == pytest.approx(expected.scale[0, j], abs=3e-6)
    np.testing.assert_allclose(expected.velocity[0], speeds, atol=4.0e-6)
    np.testing.assert_allclose(expected.track(b)[0], poses, atol=4.0e-6)
    assert sum(map(len, track._past)) < E.CONTEXT


def test_no_training_or_simulation_in_reader():
    cmd = "import sys;import visual_motion.online;assert not {'torch','mujoco'} & set(sys.modules)"
    subprocess.run([sys.executable, "-B", "-c", cmd], check=True)


def test_fault_after_partial_observation_latches():
    a = panel().view("none")
    r = R.Reader("none", "guard")

    def add(i):
        return r.feed(i, (0.3, 0.4), (), 0.0, a.images[0, 0], a.quality[0, 0])

    add(1)
    with pytest.raises(ValueError, match="sequence"):
        add(3)
    with pytest.raises(ValueError, match="aborted"):
        add(2)
    with pytest.raises(ValueError):
        R.Reader("six", "corrected", make("point"))


def test_no_unrequested_speeds_or_reused_rate_endpoints():
    args = (C.MOUNT, [0, 0, 1], None)
    zero = np.zeros((6, 3))
    cmd = np.zeros((5, 2))
    wheels = np.zeros((6, 6))
    t = R.Track("none", "guard", *args)
    with pytest.raises(ValueError, match="unexpected encoder"):
        t.update(1, cmd, wheels, zero, None)
    t = R.Track("six", "corrected", *args, make("corrected"))
    assert t.update(1, cmd, wheels, zero, None).motion.missing
    wheels[0, 3] = 0.1
    with pytest.raises(ValueError, match="wheel rate discontinuity"):
        t.update(2, cmd, wheels, zero, None)
    with pytest.raises(ValueError, match="aborted"):
        t.update(2, cmd, np.zeros((6, 6)), zero, None)


@pytest.mark.parametrize("layout", E.MODES)
def test_actual_pixel_stream(layout):
    case = C.draw(612, "gap", 1)
    a, _ = C.acquire(case)
    data, _ = C.reduce(a)
    gate = make("corrected")
    track = R.Track(layout, "corrected", C.MOUNT, a.start_up, a.frames[0], gate)
    poses = []
    for j in range(C.COUNT):
        sl = slice(j * 5, (j + 1) * 5 + 1)
        out = track.update(
            j + 1,
            a.command[j * 5 : j * 5 + 5],
            a.wheel[sl] if layout == "six" else None,
            a.gyro[sl],
            a.frames[j + 1],
        )
        np.testing.assert_array_equal(out.optical.solutions, data["images"][j])
        np.testing.assert_array_equal(out.optical.quality, data["quality"][j])
        np.testing.assert_array_equal(
            out.summary,
            data["raw"][j] if layout == "six" else data["raw"][j, [0, 1, 8]],
        )
        pos = out.motion.pose
        poses.append([pos.x, pos.y, pos.yaw])
    S = R.S
    view = E.View(
        S.Evidence.select(data["raw"][None], layout),
        data["images"][None],
        data["quality"][None],
    )
    b = E.encode(view, local())
    np.testing.assert_allclose(gate(b).track(b)[0], poses, atol=3e-6)
