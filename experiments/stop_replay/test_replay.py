from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("mujoco")
from contact_study.instrumented import Inspector
from rover_dynamics.episodes import HISTORY
from rover_dynamics.run import Trace

from .inputs import FIXTURE, load
from .demonstrate import demonstrate
from .recorder import Recorder, replay
from .sensitivity import variants, scan


@pytest.fixture(scope="module")
def drive():
    return load()


def test_frozen_fixture(drive):
    with pytest.raises(ValueError, match="changed"):
        load(FIXTURE.read_bytes()[:-2] + b"x\n")
    with pytest.raises(ValueError):
        drive.commands[2] = 0
    assert drive.commands.shape == (410, 2)
    np.testing.assert_array_equal(drive.commands[::5].repeat(5, axis=0), drive.commands)
    with pytest.raises(ValueError, match="pose count"):
        drive.warnings(drive.reference[1:])
    with pytest.raises(ValueError, match="unaligned"):
        replay(drive, 4801)


def test_delayed_intervention_makes_new_contact():
    result = demonstrate()
    assert result["alarms_ms"] == {"linear": 3800, "reach": 4800}
    rows = result["cases"]
    assert {k for k, r in rows.items() if r["first_ms"] is not None} == {"reach_late"}
    assert rows["original"]["end_error_m"] > 1.0
    hit = rows["reach_late"]
    assert hit["geometry"] == "arm_wheel_front_right"
    assert 6000 < hit["first_ms"] < 7200
    assert 0 <= hit["observed_ms"] - hit["first_ms"] <= 20
    assert hit["min_forward_m_s"] < -0.1
    assert hit["min_lateral_m_s"] < -0.1
    assert hit["remaining_m"] > 0.15


def test_every_recorded_channel_equals_independent_inspector(drive):
    rig = Inspector(drive.scene, drive.motor)
    model, log = replay(drive, 5000)
    states = [rig.prefix(HISTORY)]
    for left, right in log.trace.commands:
        states.append(rig.tick(left, right))
    trace = Trace.stack(log.trace.commands, states)
    for k, v in vars(trace).items():
        np.testing.assert_array_equal(v, getattr(log.trace, k))
    for k, key in (("peak", "peak"), ("part", "ids"), ("times", "times")):
        np.testing.assert_array_equal(
            getattr(rig.contacts(), k), getattr(log.contact, key)
        )
    for k, v in rig.contacts().summary(model).items():
        assert log.contact.describe(model)[k] == v
    xyz = log.contact.describe(model)["point_m"]
    p = drive.scene.patches[0]
    assert abs(xyz[0] - p.x) < p.half_length
    assert abs(xyz[1] - p.y) < p.half_width
    assert abs(xyz[2] - p.height) < 0.002
    # The upstream speed request has dropped to zero. Stored demand still acts.
    assert not log.trace.commands[250:].any()
    assert (log.servo[250] > 0).all()
    assert (abs(log.servo[-1]) < 1e-6).all()


@pytest.mark.parametrize("step", [1, 2, 4])
def test_branch_exactly_preserves_contact_and_queued_drive(drive, step):
    case = replace(drive, scene=replace(drive.scene, step_ms=step))
    rig = Recorder(case.scene, case.motor)
    prefix = rig.simulate(case.commands[:250])
    changed = rig.fork()
    original = rig.fork()
    assert original.model is changed.model
    before = rig.data.qpos.copy()
    saved = (rig.u.copy(), [q.copy() for q in rig.delays])
    fork = changed.simulate(np.zeros((160, 2)))
    future = original.simulate(case.commands[250:])
    assert not np.array_equal(fork.trace.qpos[-1], future.trace.qpos[-1])
    assert saved == (rig.u, rig.delays)
    np.testing.assert_array_equal(before, rig.data.qpos)
    _, full = replay(case, 5000)
    for a, b in (
        (full.trace.qpos[:251], prefix.trace.qpos),
        (full.trace.qpos[250:], fork.trace.qpos),
        (full.trace.normal[250:], fork.trace.normal),
        (full.servo[250:], fork.servo),
        (full.contact.peak[250:], fork.contact.peak),
        (full.contact.xyz[250:], fork.contact.xyz),
        (full.contact.times[250:], fork.contact.times + 5000),
    ):
        np.testing.assert_array_equal(a, b)


def test_reset_and_validation(drive):
    r = Recorder(drive.scene, drive.motor)
    a = r.simulate(drive.commands[:16])
    for bad in ([], [0.0, 0.0], [[np.nan, 0]], [[0.0, 1.5]], np.zeros((5001, 2))):
        with pytest.raises(ValueError, match="simulated commands"):
            r.simulate(bad)
    r.reset()
    assert a.key == r.simulate(drive.commands[:16]).key
    r.tick(0.2, 0.1)
    previous = r.data.qpos.copy()
    np.testing.assert_array_equal(r.simulate([[0.0, 0.0]]).trace.qpos[0], previous)


def test_sensitivity_computes_absolute_contact_time_and_shared_prefix(drive):
    for cuts in ((4000, 4000), (4050,), (), (8200,), (-20,), (5000, 4000)):
        with pytest.raises(ValueError, match="cut times"):
            scan(drive.scene, drive.motor, drive, cuts)
    table = scan(drive.scene, drive.motor, drive, (4800, 5000))
    a, b = table["runs"]
    assert table["original"]["first_ms"] is None and a["first_ms"] is None
    assert a["cut_ms"] == 4800 and b["cut_ms"] == 5000
    _, z = replay(drive, 5000)
    assert b["first_ms"] == z.contact.times[z.contact.peak > 1.0].min()
    # Now use the already changed tape as the reference. The contact is
    # in the prefix. It must survive a second intervention.
    modified = replace(drive, commands=z.trace.commands)
    idx = scan(drive.scene, drive.motor, modified, (7800,))["runs"][0]
    assert idx["first_ms"] == b["first_ms"]


def test_variants_are_unique(drive):
    all_cases = list(variants(drive))
    assert len({n for n, s, m in all_cases}) == 18
    assert len({(s, m) for n, s, m in all_cases}) == 18
