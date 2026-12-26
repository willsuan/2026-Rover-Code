"""The tire observer records curb forces and ignores ordinary ground support."""

import numpy as np
import pytest

pytest.importorskip("mujoco")
from rover_dynamics.run import Motor
from rover_dynamics.scene import Patch, Scene
from stop_replay.recorder import Recorder, THRESHOLD_N
from .rescue_witness import WheelProbe


def test_post_drive_tire_measurement_leaves_motion_unchanged():
    block = Patch(1.2, 0.47, 0.050, 0.18, 0.25, 0.72)
    scene = Scene(patches=(block,))
    commands = np.full((210, 2), 0.52)
    original = Recorder(scene, Motor()).simulate(commands)
    probe = WheelProbe(scene, Motor())
    measured = probe.simulate(commands)
    assert measured.key == original.key
    assert np.array_equal(measured.contact.peak, original.contact.peak)
    assert ("tire_wheel_front_left", "patch_0") in probe.patch_forces
    for (tire, obstacle), event in probe.patch_forces.items():
        assert tire.endswith("_left") and obstacle == "patch_0"
        assert 0 < event["first_ms"] <= event["peak_ms"] <= event["last_ms"]
        assert event["peak_n"] > THRESHOLD_N
        assert np.isfinite(event["point_m"]).all()


def test_floor_alone_creates_no_tire_block_record():
    probe = WheelProbe(Scene(), Motor())
    probe.simulate(np.zeros((10, 2)))
    assert not probe.patch_forces
