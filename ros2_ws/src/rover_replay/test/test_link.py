from dataclasses import replace

import pytest
from rover_replay.link import ADMITTED, BUDGETS, FAULTS, Item, Queue, compare, rehearse


@pytest.mark.parametrize("name", BUDGETS)
def test_aligned_and_no_stale_restart(name):
    kwargs = dict(budget=BUDGETS[name], media_bytes=ADMITTED[name], align=True)
    r = rehearse(57, **kwargs)
    assert r["continued"] and not r["first_hold_ms"]
    assert r["maximum_applied_age_ms"] < 149
    assert r["queue_peak"] <= 3 and r["status_count"] >= 24
    assert r["preview_count"] >= 30 if ADMITTED[name] else r["preview_count"] == 0
    for fault in FAULTS[1:]:
        x = rehearse(57, fault, **kwargs)
        assert x["entered"] and not x["continued"]
        assert not x["unrequested_resume_ms"] and not x["stale_eligible_ms"]
        assert 0 <= x["first_hold_ms"] - x["fault_ms"] < 150
        if fault == "host_stall":
            assert x["first_hold_ms"] - x["fault_ms"] <= 40
        if fault == "stop":
            assert x["first_hold_ms"] == x["stop_seen_ms"]


def test_bounded_queue_and_fragment_overhead():
    b = BUDGETS["medium"]
    q = Queue(b, "reserve")
    q.add(Item("preview", 0, 72))
    q.add(Item("command", 0, 44, b"a"))
    q.add(Item("command", 1, 44, b"b"))
    assert q.replaced == 1
    assert q.transmit(1, 51).data == b"b"
    assert q.transmit(3, 51) is None
    assert q.transmit(48, 51) is None
    item = q.transmit(51, 101)
    assert item.payload == 48 and item.size == 52 and not item.final
    assert q.busy <= 101


def test_oversubscription_stays_visible():
    r = compare(813)
    for options in r["profiles"].values():
        assert not options["fifo"]["continued"]
        assert options["reserved"]["preview_count"] == 0
        assert options["aligned"]["continued"]


def test_no_budget_for_status_is_reported():
    b = replace(BUDGETS["narrow"], cadence_ms=50)
    r = rehearse(834, budget=b, media_bytes=0)
    assert r["status_count"] == 0 and r["status_p95_ms"] is None
    with pytest.raises(ValueError):
        replace(b, bps=0)
