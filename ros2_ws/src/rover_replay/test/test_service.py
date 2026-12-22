from dataclasses import replace
import pytest
from rover_replay.clock import Stamp
from rover_replay.manip.service import (
    Service,
    Changeover,
    Handoff,
    Profile,
    Reading,
    CONTROLS,
)
from rover_replay.service_trial import trial, FAULTS


@pytest.mark.parametrize("control", CONTROLS)
def test_all_control_outcomes_and_faults(control):
    r = trial(control=control, detail=True)
    assert r["phase"] == "verified"
    assert r["changeover_ms"] < 600000
    assert r["trace"][-1]["fields"]["indicator"] == CONTROLS[control].outcome
    assert r["transitions"][-1][0] - r["transitions"][-2][0] >= 160
    for f in FAULTS[1:]:
        bad = trial(control=control, fault=f)
        assert bad["phase"] == "held" and bad["reason"]


def profile():
    return Profile(3, 7, "clamp", "station-7", 5.0, 0.3)


def changeover():
    p = profile()
    change = Changeover(0, 6, p)
    for i, (event, observer) in enumerate(change.requirements):
        assert not change.ready(100 * i)
        change.present(
            100 * i, Handoff(Stamp(3, 100 * i), 7, event, observer, p.fingerprint, True)
        )
    return change


def test_old_generation_and_missing_proof():
    p = profile()
    with pytest.raises(ValueError):
        Changeover(0, 5, p)
    with pytest.raises(ValueError):
        replace(p, max_force_n=float("nan"))
    change = Changeover(0, 6, p)
    with pytest.raises(ValueError):
        change.present(
            10, Handoff(Stamp(3, 5), 7, "rest", "encoders", p.fingerprint, True)
        )
    assert not change.ready(15)
    with pytest.raises(ValueError):
        Service(602, change, "latch")


def test_no_double_use_or_stale_profile():
    c = changeover()
    assert c.ready(602)
    assert not c.ready(2600)
    fresh = changeover()
    with pytest.raises(ValueError):
        Service(602, fresh, "button")
    Service(602, fresh, "latch")
    with pytest.raises(ValueError):
        Service(603, fresh, "latch")


@pytest.mark.parametrize("item", ["unknown", "empty", None])
def test_occupied_drawer_evidence_is_specific(item):
    c = changeover()
    s = Service(610, c, "drawer-close")
    x = Reading(
        Stamp(3, 620),
        1,
        Stamp(3, 618),
        c.profile.fingerprint,
        "drawer-close",
        0.120,
        "m",
        0.0,
        0.0,
        0.0001,
        0.0,
        True,
        True,
        True,
        True,
        True,
        "initial",
        "fixture-sensor",
        item,
    )
    assert s.update(625, x) == "held" and s.reason == "drawer_occupancy"
    assert s.update(630, replace(x, inventory="case-seated")) == "held"
