"""Use paired course masks, exact alarms and physical prefix replay."""

from types import SimpleNamespace
import numpy as np
import pytest

from . import evaluate as ev, intervention as iv
from .test_warning import inputs


def labels():
    return dict(
        active=np.array([1, 1, 1, 1, 1, 1, 0, 1], bool),
        declined=np.array([0, 0, 0, 0, 0, 0, 1, 0], bool),
        good=np.array([1, 0, 1, 0, 0, 0, 0, 0], bool),
        miss=np.array([0, 1, 0, 1, 0, 0, 0, 0], bool),
        first_ms=np.array([-1, -1, -1, -1, 4200, 4398, -1, -1]),
        end_ms=np.array([8200, 8200, 8200, 8200, 4200, 4398, 0, 8200]),
        end_m=np.array([0.04, 1.0, 0.06, 0.26, 0.42, 2.0, 3.0, 0.13]),
    )


def test_fault_preserves_prefix_and_input():
    obs = inputs()
    x = obs.measured.copy()
    st = ev.fault(obs, "frozen")
    fake = ev.fault(obs, "reference")
    np.testing.assert_array_equal(obs.measured, x)
    for altered in (st, fake):
        np.testing.assert_array_equal(altered.measured[:, :16], x[:, :16])
        assert altered.requests is obs.requests and altered.goal is obs.goal
    np.testing.assert_array_equal(st.measured[:, 16:], x[:, 15:16].repeat(20, axis=1))
    np.testing.assert_array_equal(fake.measured[:, 16:], obs.target[:, 16:])


def test_outcomes_and_pairs():
    d = labels()
    g = ev.categories(d)
    a = np.array([-1, 5800, 7000, 6000, 3800, 4000, -1, 1000])
    b = np.array([-1, -1, -1, 5200, -1, -1, -1, -1])
    z = ev.outcome(g, d, a)
    assert (z["good"], z["miss"], z["other"], z["strike"], z["declined"]) == (
        1,
        2,
        1,
        2,
        0,
    )
    assert z["early"] == 1 and z["before_400"] == 1
    assert z["miss_ms"]["median"] == 5900
    z = ev.compare(g, dict(linear=a, reach=b))
    assert z["early"]["delta"]["mean"] == 0 and z["early"]["only_reach"] == 1
    assert z["false"]["delta"]["mean"] == 0.5
    assert z["other"]["delta"] is None
    assert z["difference_ms"]["median"] == 800
    a[4] = 4200
    with pytest.raises(ValueError):
        ev.outcome(g, d, a)
    d["good"][1] = True
    with pytest.raises(ValueError):
        ev.categories(d)


def test_missing_or_shifted_forks():
    t = dict(
        first_ms=None,
        unsettled=False,
        excessive_tilt=False,
        travel_m=0.03,
        from_zero_m=0.01,
        original_travel_m=2.0,
        original_limit_ms=1200,
        limit_ms=0,
        end_m=0.25,
    )

    def example(i, kind, first, updated):
        results = {} if updated is None else {"linear": {"outcomes": {"0": updated}}}
        return dict(arm="rolling", index=i, group=kind, first_ms=first, results=results)

    rows = [
        example(0, "strike", 4012, t),
        example(1, "strike", 5434, None),
        example(2, "strike", 2116, dict(t, first_ms=2256)),
        example(3, "good", -1, dict(t, first_ms=3434)),
        example(4, "declined", -1, None),
    ]
    z = iv.summary(rows, "rolling", "linear", 0)
    assert z["before"] == 3 and z["after"] == 3 and z["persisted"] == 1
    assert z["cleared"] == [0] and z["new"] == [3]
    assert z["groups"]["good"]["strike"] == 1
    assert z["groups"]["declined"]["travel_m"] is None


def test_actuator_queues_persist_and_prefix_is_checked():
    from rover_dynamics.scene import Scene
    from rover_dynamics.run import Motor, Trace

    rig = iv.Inspector(Scene(), Motor(delay=(8, 7)))
    u = np.zeros((iv.TICKS, 2))
    u[:150] = 0.45
    states = [rig.prefix(iv.HISTORY)]
    for left, right in u:
        states.append(rig.tick(left, right))
    orig = Trace.stack(u, states)
    c = SimpleNamespace(ground=Scene(), motor=dict(delay=(8, 7)))
    raw = dict(
        commands=u,
        poses=orig.pose,
        tilt=orig.tilt,
        peak=rig.contacts().peak,
        belly=orig.belly,
        intended=orig.pose,
    )
    z, h = iv.replay(c, raw, 90)
    np.testing.assert_array_equal(z.pose[:98], orig.pose[:98])
    assert np.any(z.pose[110:] != orig.pose[110:])
    assert not z.commands[90:].any()
    m = iv.measure(raw, z, h, 80, 90)
    assert 0.005 < m["from_zero_m"] < m["travel_m"] < m["original_travel_m"]
    raw["peak"][89, 2] += 1
    with pytest.raises(ValueError, match="prefix"):
        iv.replay(c, raw, 90)
    assert (u[:150] == 0.45).all()
