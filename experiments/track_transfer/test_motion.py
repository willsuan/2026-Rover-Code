"""Tests use synthetic kinematics alone. They need no third-party recordings."""

from dataclasses import replace
import numpy as np
import pytest
from rover_replay.records import digest
from . import recordings as r, mechanics as m, memory


def sample(n=96):
    clock = 10**18 + np.arange(n, dtype=np.int64) * 100_000_000
    rng = np.random.default_rng(3412)
    ctl = np.repeat(rng.uniform([-1, -1.8], [1, 1.8], (n, 2)), 3, axis=0)[:n]
    imu = rng.normal(scale=0.01, size=(n, 3))
    imu[:, 2] += ctl[:, 1]
    rates = np.column_stack([ctl[:, 0], np.zeros(n), ctl[:, 1]])
    path = np.vstack([np.zeros(3), m.integrate(rates[None])[0, :-1]])
    return r.Drive(clock, path, imu, ctl)


def data():
    d = sample()
    ix, counts = r.windows(d, 1, False)
    packet, path, observed = r.segment(d, ix)
    return r.Panel(
        packet, observed, path, np.arange(len(ix)) % 3, ix, "fit", True, counts
    )


def test_registry_split_is_by_recording_before_site():
    fit, dev = r.catalog("fit"), r.catalog("dev")
    assert not set(fit) & set(dev)
    assert len(fit) == 61 and len(dev) == 14
    assert (
        r.phase("nominal_test_set/drive_gravel_pit_casault__1__running_state")
        == "gravel"
    )
    assert (
        r.phase("train/drive_gravel_pit_casault__8__back_to_geofence_state") == "gravel"
    )
    assert r.phase("nominal_test_set/grass_1__1__running_state") == "grass"
    for key in (
        "train/../x__1__running_state",
        "train/grass_2__4__arbitrary_state",
        "../",
    ):
        with pytest.raises(ValueError, match="unrecognized"):
            r.phase(key)
    with pytest.raises(ValueError, match="unknown split"):
        r.catalog("extra")


def test_parse_units_and_clock_precision():
    origin = 10**18 + 3
    rows = [
        str(origin + i * 100000001) + ",6.8,4,2,0,0,0,1,8,7,6,0.1,0.2,0.3,1.4,-0.5"
        for i in range(3)
    ]
    raw = (r.COLUMNS + "\n" + "\n".join(rows) + "\n").encode()
    out = r.read(raw, len(raw), digest(raw))
    np.testing.assert_array_equal(np.diff(out.stamps), 100000001)
    np.testing.assert_allclose(out.pose[1], [6.8, 4, 0])
    np.testing.assert_allclose(out.imu[1], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(out.controls[1], [-0.5, 1.4])
    with pytest.raises(ValueError, match="differs"):
        r.read(raw, len(raw), "0" * 64)
    for changed in (
        raw.replace(b"speed", b"Speed"),
        raw.replace(b",0,1,8", b",0,0,8"),
        raw.replace(b"6.8", b"nan"),
    ):
        with pytest.raises(ValueError):
            r.read(changed, len(changed), digest(changed))


def test_local_geometry_invariant_to_reference_pose():
    d = sample()
    ix = np.array([12, 36, 51])
    q, y, truth = r.segment(d, ix)
    rotated = np.column_stack(
        [r.local(d.pose[:, :2], -2.9) + [102.0, -37.0], r.wrap(d.pose[:, 2] + 2.9)]
    )
    z, y2, future = r.segment(replace(d, pose=rotated), ix)
    np.testing.assert_allclose(q.history, z.history, atol=1e-12)
    np.testing.assert_allclose(truth, future, atol=1e-12)
    np.testing.assert_allclose(y, y2, atol=1e-12)
    np.testing.assert_allclose(m.integrate(m.immediate(q)), y, atol=1e-12)


def test_unobserved_future_does_not_change_any_feature():
    d = sample()
    q, y, z = r.segment(d, np.array([20]))
    d.pose[21:] += 0.5
    d.imu[20:] += 0.5
    d.controls[40:] -= 0.5
    a, b, c = r.segment(d, np.array([20]))
    assert not np.array_equal(y, b) and not np.array_equal(z, c)
    np.testing.assert_array_equal(q.history, a.history)
    np.testing.assert_array_equal(q.control, a.control)
    for i in (1, 4, 10, 20):
        np.testing.assert_array_equal(m.immediate(q)[:, :i], m.immediate(a.prefix(i)))


def test_gaps_repeats_reserved_and_short_sequences():
    d = sample(32)
    ix, metrics = r.windows(d, 1, False)
    assert len(ix) == 2 and metrics["used"] == 2
    d.controls[:] = [0.2001, 0]
    assert not r.blocked(d.controls).any()
    d.controls[30] = [0, 0]
    ix, a = r.windows(d, 1, True)
    assert not len(ix) and a["reserved"] == 2
    assert r.blocked(np.array([[-0.1, -0.7], [0.1, 0.7]])).all()
    for bad in (0, 68_000_000, 140_000_000):
        d = sample(32)
        d.stamps[3] = d.stamps[2] + bad
        assert not len(r.windows(d, 1, False)[0])
    d = sample(31)
    d.stamps[11:] += np.arange(20) * 6_000_000
    assert r.windows(d, 1, False)[1]["irregular"] == 1
    assert not len(r.windows(sample(28), 1, False)[0])


def test_admission_and_frozen_faults():
    d = sample()
    args = [
        d.stamps[None, :11],
        d.pose[None, :11],
        d.imu[None, :10],
        d.controls[None, :10],
        d.controls[None, 10:30],
    ]
    q = r.admitted(*args, valid=True, mode=r.ACTIVE)
    assert np.array_equal(q.intervene("delay").control[:, :2], q.history[:, -2:, :2])
    assert not q.intervene("odometry").history[:, :, 2:5].any()
    assert not np.diff(q.intervene("frozen").history[:, :, 7], axis=1).any()
    np.testing.assert_array_equal(q.reflect().reflect().history, q.history)
    for valid, mode in ((False, r.ACTIVE), (True, "ready_state"), (1, r.ACTIVE)):
        with pytest.raises(ValueError, match="unavailable"):
            r.admitted(*args, valid=valid, mode=mode)
    d.stamps[4] = d.stamps[3]
    with pytest.raises(ValueError, match="gap"):
        r.admitted(*args, valid=True, mode=r.ACTIVE)
    with pytest.raises(ValueError, match="prefix"):
        q.prefix(21)
    with pytest.raises(ValueError, match="two controls"):
        q.intervene("shift")
    with pytest.raises(ValueError, match="unrecognized"):
        q.intervene("surprise")


def test_fitted_readers_are_prefix_consistent_and_never_train_on_tests():
    panel = data()
    q = panel.request
    a = m.fit(panel, nonlinear=False)
    b = m.fit(panel, nonlinear=True)
    c = memory.fit(panel)
    with pytest.raises(ValueError, match="fit"):
        memory.fit(replace(panel, active=False))
    with pytest.raises(ValueError, match="training"):
        m.fit(replace(panel, split="dev"), nonlinear=True)
    np.testing.assert_array_equal(m.Response.load(b.dump()).rates(q), b.rates(q))
    np.testing.assert_array_equal(c.rates(q), c.rates(q.intervene("odometry")))
    hold = m.benchmarks(q, a, b)
    assert hold["hold"].shape == panel.trajectory.shape
    for n in (1, 4, 11, 19):
        short = q.prefix(n)
        for k, v in m.benchmarks(short, a, b).items():
            np.testing.assert_allclose(hold[k][:, :n], v, atol=1e-12)
        np.testing.assert_allclose(c.rates(q)[:, :n], c.rates(short), atol=1e-12)
    assert not np.allclose(c.rates(q), c.rates(q.intervene("shift")))
    with pytest.raises(ValueError, match="lag"):
        m.delay(q, 10)
    with pytest.raises(ValueError, match="persistence"):
        replace(b, persistence=(1.0, 1.0, 1.0))
