"""Count every original request and preserve the physical pre-cut trace."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
from stop_replay import inputs, recorder
from . import stop_score, stop_trial


def test_registered_reaction_delays_and_confirmation():
    assert stop_trial.schedule(dict(twist=200, confirmed=600)) == {
        "delay_0": 200,
        "delay_100": 300,
        "delay_200": 400,
        "delay_400": 600,
        "confirmed": 600,
    }
    assert all(
        x is None
        for x in stop_trial.schedule(dict(twist=None, confirmed=None)).values()
    )
    for first, second in [(200, 200), (None, 200), (100, None), (-200, None)]:
        with pytest.raises(ValueError):
            stop_trial.schedule(dict(twist=first, confirmed=second))


def test_request_cut_is_an_independent_copy_at_a_tick_boundary():
    commands = np.ones((12, 2))
    commands.flags.writeable = False
    trial = stop_trial.request_copy(commands, 100)
    assert commands.all() and trial[:5].all() and not trial[5:].any()
    for t in (-20, 21, 240, True):
        with pytest.raises(ValueError):
            stop_trial.request_copy(commands, t)


def test_real_servo_queue_persists_and_one_cut_introduces_force():
    case = inputs.load()
    base = recorder.Recorder(case.scene, case.motor).simulate(case.commands)
    raw = dict(
        commands=case.commands,
        poses=base.trace.pose,
        peak=base.contact.peak,
        end_twist=base.trace.twist[-10:],
    )
    course = SimpleNamespace(motor=asdict(case.motor), ground=case.scene)
    original, trials = stop_trial.interventions(
        course, raw, dict(a=4800, b=5000, c=5000)
    )
    assert set(trials) == {4800, 5000} and original.key == base.key
    assert trials[4800].measure()["first_ms"] is None
    hit = trials[5000].measure()
    assert not hit["prefix_strike"] and 6000 < hit["first_ms"] < 7200
    assert hit["travel_after_m"] > 0.15 and hit["changed"]
    delayed = trials[5000].recording
    assert not delayed.trace.commands[250:].any() and (delayed.servo[250] > 0).all()
    assert not (raw["peak"] > 1.0).any()
    # The forward solve at the shared boundary is part of the prefix.
    delayed.contact.peak[249, -1] += 10
    with pytest.raises(ValueError, match="prefix"):
        stop_trial.check_prefix(original, delayed, 250)


def test_denominator_new_strikes_and_prefix_events():
    def row(
        i,
        *,
        success=False,
        declined=False,
        hit=None,
        cut=None,
        after=None,
        prefix=False,
    ):
        alerts = stop_trial.schedule(dict(twist=cut, confirmed=None))
        branch = dict(
            first_ms=after,
            prefix_strike=prefix,
            changed=not prefix,
            travel_after_m=0.05,
            unsettled=False,
        )
        trials = {str(t): branch for t in alerts.values() if t is not None}
        return dict(
            id=str(i),
            success=success,
            declined=declined,
            first_ms=hit,
            unsettled=False,
            schedule=alerts,
            trials=trials,
        )

    rows = [
        row(0, declined=True),
        row(1, success=True),
        row(2, success=True, cut=200),
        row(3, hit=1800, cut=1000),
        row(4, hit=500, cut=800, after=500, prefix=True),
        row(5, cut=1400, after=2000),
        row(6, hit=2200),
    ]
    result = stop_score.summarize(rows)
    assert result["original"] == dict(
        requests=7, declined=1, departures=6, success=2, strike=3, unsettled=0
    )
    immediate = result["interventions"]["delay_0"]
    assert immediate["cuts"] == 4 and immediate["nuisance"] == 2
    assert immediate["success"] == 1 and immediate["lost"] == ["2"]
    assert immediate["strike"] == 3 and immediate["prefix_strikes"] == ["4"]
    assert immediate["added"] == ["5"] and immediate["removed"] == ["3"]
    assert result["interventions"]["confirmed"]["cuts"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        stop_score.summarize(rows + [rows[0]])


def test_pinned_warning_example_without_training_files():
    pytest.importorskip("_swept_clearance")
    from . import stop_example

    with pytest.raises(ValueError, match="changed"):
        stop_example.load(stop_example.FIXTURE.read_bytes() + b" ")
    result = stop_example.demonstrate()
    assert result["alarms"]["twist"] == 3400 and result["alarms"]["confirmed"] == 3600
    assert result["original"]["geometry"] == "arm_wheel_rear_right"
    trials = result["branches"]
    assert set(trials) == {3400, 3500, 3600, 3800}
    assert trials[3400]["first_ms"] is None
    assert 0.14 < trials[3400]["travel_after_m"] < 0.16
    assert 3750 < trials[3600]["first_ms"] < 3900
    assert trials[3800]["first_ms"] == result["original"]["first_ms"]


def test_adverse_stop_example_cannot_substitute_the_favorable_tape():
    pytest.importorskip("_swept_clearance")
    from . import stop_example

    with pytest.raises(ValueError, match="D/172 source changed"):
        stop_example.load(stop_example.FIXTURE.read_bytes(), road="D/172")
    result = stop_example.demonstrate(road="D/172")
    assert result["alarms"]["twist"] == 2400
    assert result["alarms"]["confirmed"] == 2600
    assert result["original"]["first_ms"] is None
    branches = result["branches"]
    assert set(branches) == {2400, 2500, 2600, 2800}
    for t, data in branches.items():
        assert not data["prefix_strike"]
        assert data["first_ms"] > t and data["geometry"] == "arm_wheel_front_right"
    assert branches[2400]["first_ms"] > branches[2800]["first_ms"]
    assert branches[2400]["travel_after_m"] > 0.3
