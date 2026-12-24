from dataclasses import replace

import numpy as np
import pytest

from rover_replay.identification import load_trace

mj = pytest.importorskip("mujoco")

if mj:
    from .run import Rig, Scene, Motor, planar
    from .scene import Patch
    from .convergence import difference


def test_settling_loads_torque_and_roll_coupling():
    for weight in (0, 11):
        r = Rig(Scene(payload_kg=weight, payload_xy=(0.16, -0.08)))
        a = r.reset()
        assert np.min(a.normal) > 30
        assert a.normal.sum() == pytest.approx((36.9693 + weight) * 9.81, abs=0.001)
        assert not a.belly
        assert r.model.nu == 7
        r.data.qvel[:] = 0
        for x, y, wanted in [
            (0.005, -0.005, 0),
            (0.004, 0, -60),
            (0.4, 0, -2000),
            (-0.4, 0, 2000),
        ]:
            r.data.qpos[r.hinges[0]] = x
            r.data.qpos[r.hinges[2]] = y
            r.observe()
            assert r.data.actuator_force[6] == pytest.approx(wanted, abs=1e-7)
        r.data.qpos[r.hinges[0]] = 0
        r.data.qvel[r.model.joint("rocker_left").dofadr[0]] = 0.25
        r.observe()
        assert r.data.actuator_force[6] == pytest.approx(-20, abs=1e-7)


def test_projection_uses_local_angular_and_global_linear_rates():
    rng = np.random.default_rng(147)
    m = Rig().model
    for _ in range(25):
        q = m.qpos0.copy()
        q[3:7] = np.r_[1, rng.uniform(-0.18, 0.18, 3)]
        q[3:7] /= np.linalg.norm(q[3:7])
        v = rng.uniform(-1, 1, m.nv)
        now, t, _ = planar(q, v)
        mj.mj_integratePos(m, q, v, 1e-7)
        future = planar(q, v)[0]
        assert t[2] == pytest.approx((future[2] - now[2]) * 1e7, abs=2e-7)
        x, y = (future[:2] - now[:2]) * 1e7
        c, s = np.cos(now[-1]), np.sin(now[-1])
        np.testing.assert_allclose(t[:2], [c * x + s * y, c * y - s * x], atol=1e-8)
    q[3:7] = [0, 1, 0, 0]
    with pytest.raises(ValueError):
        planar(q, v)


def test_repeatable_and_velocity_trace_is_end_aligned():
    r = Rig(motor=Motor(delay=(2, 4)))
    u = np.array([[0.6, 0.6]] * 140 + [[0.0, 0.0]] * 50)
    a = r.run(u)
    b = r.run(u)
    for field in a.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    out = load_trace(a.as_csv())
    np.testing.assert_array_equal(out[:, 0], np.arange(len(u)) * 20)
    np.testing.assert_array_equal(out[:, 1:3], u)
    np.testing.assert_array_equal(out[:, 3:9], a.rates[1:])
    np.testing.assert_array_equal(out[:, 9], a.twist[1:, 0])
    np.testing.assert_array_equal(out[:, 10], a.twist[1:, 2])
    assert np.max(np.abs(a.rates[:3])) < 1e-5
    assert a.rates[3, 0] > a.rates[3, 3] + 0.15
    assert 1.45 < a.pose[-1, 0] < 1.75


def test_counter_rotation_and_zero_input():
    r = Rig()
    still = r.run(np.zeros((80, 2)))
    assert np.max(np.abs(still.pose[-1] - still.pose[0])) < 1e-5
    ccw = r.run(np.tile([-0.42, 0.42], (160, 1)))
    cw = r.run(np.tile([0.42, -0.42], (160, 1)))
    assert ccw.pose[-1, 2] > 1 and cw.pose[-1, 2] < -1
    assert np.max(abs(ccw.torque)) <= r.scene.torque_nm
    assert ccw.summary()["low_load_fraction"] == 0
    # A kinematic no-slip pivot would substantially overstate rotation.
    assert ccw.pose[-1, 2] < 0.8 * (3.2 * 0.84 / 0.93)
    with pytest.raises(ValueError):
        difference(ccw, cw)


def test_linkage_and_time_resolution():
    s = Scene(patches=(Patch(1.2, 0.47, 0.075, 0.18, 0.25, 0.72),))
    u = np.tile([0.50, 0.50], (250, 1))
    a = Rig(s).run(u)
    b = Rig(replace(s, step_ms=1)).run(u)
    c = Rig(replace(s, linkage=False)).run(u)
    error = difference(a, b)
    assert error["max_m"] < 0.01 and error["max_rad"] < 0.01
    assert a.summary()["peak_linkage_deg"] < 0.15
    assert c.summary()["peak_linkage_deg"] > 1.0
    assert c.tilt.max() > a.tilt.max()
    assert np.max(np.abs(a.suspension[:, 1])) > 0.1


def test_invalid_drive_inputs():
    r = Rig()
    for commands in (
        np.zeros((0, 2)),
        np.zeros((8, 3)),
        [[np.nan, 0]],
        [["1", "0"]],
        [[1.3, 0]],
    ):
        with pytest.raises(ValueError):
            r.run(commands)
    for datum in (True, 1.21, float("nan")):
        with pytest.raises(ValueError):
            r.tick(0, datum)
    for field in ({"gain": (1, 0, 1, 1)}, {"delay": (-1, 1)}, {"response_s": (0, 0)}):
        with pytest.raises(ValueError):
            Motor(**field)
