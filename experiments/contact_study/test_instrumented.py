import numpy as np
import pytest


def test_warm_start_order_complete_tick_trace_and_latch():
    pytest.importorskip("mujoco")
    from rover_dynamics.run import Rig, Motor
    from rover_dynamics.scene import Scene
    from .instrumented import Inspector

    motor = Motor(delay=(0, 4), response_s=(0.07, 0.095), gain=(0.9, 1.0, 1.1, 1.05))
    scene = Scene()
    a, b = Rig(scene, motor), Inspector(scene, motor)
    with pytest.raises(ValueError):
        b.contacts()
    with pytest.raises(ValueError):
        b.prefix(0)
    for _ in range(20):
        state = a.tick(0.0, 0.0)
    initial = b.prefix(20)
    np.testing.assert_array_equal(initial.qpos, state.qpos)
    controls = np.random.default_rng(334).uniform(-0.6, 0.8, (20, 2))
    for u in controls:
        expected = a.tick(*map(float, u))
        actual = b.tick(*u)
        for key, x in vars(expected).items():
            np.testing.assert_array_equal(x, getattr(actual, key))
    assert b.contacts().peak.shape == (20, 11)
    assert not b.contacts().fine.any()
    with pytest.raises(ValueError):
        b.tick(1.3, 0.0)
    with pytest.raises(ValueError):
        b.prefix(2)
    b.reset()
    with pytest.raises(ValueError):
        b.contacts()


def test_peak_and_boundary_timestamp():
    pytest.importorskip("mujoco")
    from rover_dynamics.run import Rig
    from .instrumented import Impact

    rig = Rig()
    peak = np.zeros((10, 11))
    part = np.full_like(peak, -1, dtype="i4")
    peak[0, 0] = 1.0
    peak[1, 3] = 2.0
    peak[2, 10] = 4.0
    peak[3, 0] = 3.0
    part[peak > 0] = rig.model.geom("arm_wheel_front_right").id
    summary = Impact(peak, part).summary(rig.model)
    assert summary == dict(
        first_ms=26,
        observed_ms=60,
        peak_n=4.0,
        geometry="arm_wheel_front_right",
        fine_ticks=3,
        sampled_ticks=1,
    )


def test_snapshot_summary_keeps_missed_contact_and_failed_drive():
    pytest.importorskip("mujoco")
    from .trajectory_audit import summarize

    only = dict(
        first_ms=10,
        observed_ms=None,
        geometry="front",
        success=True,
        no_contact_success=False,
        fine_ticks=2,
        sampled_ticks=0,
    )
    both = dict(only, first_ms=38, observed_ms=40, success=False, sampled_ticks=1)
    clean = dict(
        only, first_ms=None, geometry=None, no_contact_success=True, fine_ticks=0
    )
    result = summarize([only, both, clean])
    assert result["fine"] == 2 and result["additional"] == 1 and result["coarse"] == 1
    assert result["success"] == 2 and result["no_contact_success"] == 1
    assert (
        result["earlier"] == 1
        and result["delay_max_ms"] == 2
        and result["parts"] == {"front": 2}
    )
    with pytest.raises(ValueError):
        summarize([dict(both, first_ms=42)])
