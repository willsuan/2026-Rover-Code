from copy import deepcopy
import pytest
from rover_replay.manip.jaw import JawLoop
from rover_replay.manip.pick_trial import trial
from rover_replay.manip_exchange import inspect
from rover_replay.records import Profile


@pytest.mark.parametrize("target", [5.99, 10.01, None, True, float("nan")])
def test_reject_unknown_effort(target):
    with pytest.raises(ValueError):
        JawLoop(target)


def test_bounded_adjustment_and_release():
    control = JawLoop(9.2)
    for ms in range(0, 201, 20):
        previous = control.trim
        control.update(ms, 3, 3, contact=True)
        assert abs(control.trim - previous) <= 0.00095001
        assert control.request(0.026, 0.026) <= 0.030501
    assert control.trim == 0.0045
    control.update(220, 11, 11, contact=True, release=True)
    assert control.request(0.0, 0.026) == 0
    with pytest.raises(ValueError):
        control.update(240, 11, 11, contact=True)


@pytest.mark.parametrize(
    "invalid",
    [
        (1, 4, True),
        (12, 14, True),
        (22, 8, False),
        (44, 4, True),
        (21, float("nan"), True),
    ],
)
def test_feedback_failure_latches(invalid):
    c = JawLoop(9)
    c.update(1, 8, 8, contact=True)
    ms, f, t = invalid
    with pytest.raises(ValueError, match="trim_feedback"):
        c.update(ms, f, 8, contact=t)
    with pytest.raises(ValueError):
        c.request(0.026, 0.026)
    with pytest.raises(ValueError):
        c.update(21, 8, 8, contact=True)


def test_replay_recomputes_trim():
    pytest.importorskip("mujoco")
    r = trial(972, detail=True, effort_n=9.2)
    assert 0 < r["peak_trim_m"] <= 0.0045 and r["peak_jaw_n"] < 13
    assert inspect(r, Profile.read())["phase"] == "verified"
    for key in ("ms", "trim_m", "right_n"):
        changed = deepcopy(r)
        changed["jaw_feedback"][5][key] += 1
        with pytest.raises(ValueError):
            inspect(changed, Profile.read())
    changed = deepcopy(r)
    changed["jaw_feedback"].append(False)
    with pytest.raises(ValueError):
        inspect(changed, Profile.read())


@pytest.mark.parametrize("fault", ["drop_video", "slip", "changed", "stale", "smooth"])
def test_effort_never_overrides_held_state(fault):
    pytest.importorskip("mujoco")
    r = trial(362, fault, effort_n=9.2, detail=True)
    assert r["outcome"] == "held"
    assert inspect(r, Profile.read())["phase"] == "canceling"
