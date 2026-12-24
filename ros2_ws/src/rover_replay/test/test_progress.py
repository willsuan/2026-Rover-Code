"""A passive progress score never substitutes for receipt validation."""

from dataclasses import replace
import math

import pytest

from rover_replay.clock import Stamp
from rover_replay.progress import (
    AGE_MS,
    PERIOD_MS,
    STEPS,
    Linear,
    Monitor,
    Reference,
    Sample,
)


def path():
    scheduled = tuple((0.08 * k, 0.0, 0.0) for k in range(STEPS))
    return Reference(
        "trip", 4, 2, 1000, "local", "independent", scheduled, (2.88, 0.0, 0.0)
    )


def sample(m, k=0):
    t = m.plan.start_ms + PERIOD_MS * k
    req = 0.5 if k else 0.0
    return Sample(
        m.identity,
        m.plan.source,
        k,
        Stamp(2, t, 2),
        t + 3,
        True,
        True,
        (0.080001 * k + 0.001, 0.0, 0.0),
        ((req, req),) * 2,
    )


def record(m, k=0, **changes):
    return m.add(replace(sample(m, k), **changes), now_ms=1010 + PERIOD_MS * k)


def test_binding_and_freshness():
    m = Monitor(path())
    s = m.check(1000)
    assert not s.fault and not s.usable(m.identity, 1000)
    v = record(m)
    assert v.count == 1 and v.usable(m.identity, 1010)
    assert not v.usable(m.identity, 1009)
    assert v.usable(m.identity, 1000 + AGE_MS - 3)
    assert not v.usable(m.identity, 1000 + AGE_MS - 2)
    assert not v.usable(replace(m.plan, generation=5).identity, 1010)
    assert not m.check(1299).fault
    assert m.check(1300).fault == "pose_gap"
    assert record(m, 1).fault == "pose_gap"


@pytest.mark.parametrize(
    "changes,reason",
    [
        (dict(sequence=1), "pose_order"),
        (dict(source="other"), "pose_binding"),
        (dict(taken=Stamp(1, 1000)), "pose_binding"),
        (dict(reference="other"), "pose_binding"),
        (dict(taken=Stamp(2, 1010)), "pose_order"),
        (dict(received_ms=1001), "pose_clock"),
        (dict(received_ms=1011), "pose_clock"),
        (dict(healthy=False), "pose_source"),
        (dict(independent=1), "pose_source"),
        (dict(previous=((0.0, 0.2),) * 2), "progress_initial_demand"),
        (dict(previous=((0.0, 0.96),) * 2), "progress_values"),
        (dict(measured=(0.0, 0.0, math.nan)), "progress_values"),
        (dict(measured=(0.0, 0.0)), "progress_values"),
    ],
)
def test_bad_record_latches(changes, reason):
    m = Monitor(path())
    s = record(m, 0, **changes)
    assert s.fault == reason and s.score is None
    assert record(m) == s and m.check(5000) == s
    assert not s.usable(m.identity, 1010)


def test_repeated_poses_or_reference_are_unknown():
    for frozen in (True, False):
        m = Monitor(path())
        for k in range(3):
            z = record(
                m, k, measured=(0.01, 0.0, 0.0) if frozen else m.plan.scheduled[k]
            )
        assert z.fault == "pose_repeated" and z.score is None
    m = Monitor(path())
    z = record(m)
    assert not z.fault
    assert record(m).fault == "pose_order"


def test_missing_reversed_and_late():
    m = Monitor(path())
    assert m.check(1099).fault == ""
    assert m.check(1010).fault == "clock_reversed"
    m = Monitor(path())
    assert m.check(1100).fault == "pose_gap"
    m = Monitor(path())
    assert m.add(sample(m), now_ms=1098).fault == "pose_clock"


def test_latched_warning_survives_receipt_loss():
    m = Monitor(path())
    alarms = []
    for k in range(STEPS):
        s = record(m, k, measured=(0.001 * k, 0.001, 0.001))
        assert not s.fault
        if s.warning_ms is not None:
            alarms.append(s.warning_ms)
    assert len(alarms) > 1 and len(set(alarms)) == 1
    z = record(m, STEPS)
    assert z.fault == "pose_order" and z.warning_ms == alarms[0]
    assert z.score is None and not z.usable(m.identity, 8210)


def test_reference_dimensions_and_model_readonly():
    with pytest.raises(ValueError):
        replace(path(), scheduled=path().scheduled[:-1])
    with pytest.raises(ValueError):
        replace(path(), goal=(1.0, float("inf"), 0.0))
    with pytest.raises(ValueError):
        Linear().weight[3] = 7.0
