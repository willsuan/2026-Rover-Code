from dataclasses import replace
import math

import pytest

from rover_replay.clock import Stamp
from rover_replay.delivery_trial import (
    FIRST,
    SECOND,
    FAULTS,
    frame,
    replay,
    sample,
    timeline,
    trial,
)
from rover_replay.manip.custody import DeliveryBook, Transfer


def new():
    return Transfer(FIRST, 1, capacity_kg=0.25, grip="parallel")


@pytest.mark.parametrize("seed", [0, 17, 91])
def test_stages_and_deterministic_replay(seed):
    result = trial(seed, detail=True)
    assert result["outcome"] == ["verified", "verified"]
    assert result["departures"] == 2 and not result["unconfirmed_departures"]
    for i, order in enumerate((FIRST, SECOND)):
        assert result["ledger"][i] == replay(order, result["inputs"][order.reference])
        assert result["ledger"][i]["possession"] == "empty"
    first = result["inputs"][FIRST.reference]
    assert replay(FIRST, first[:6])["reason"] == "truncated"
    with pytest.raises(ValueError):
        replay(FIRST, first + [first[-1]])


@pytest.mark.parametrize("fault", FAULTS[1:])
def test_holds_block_stage_two(fault):
    result = trial(82, fault, detail=True)
    assert (
        result["outcome"] == ["held", "pending"]
        and not result["unconfirmed_departures"]
    )
    assert result["ledger"][0]["order"]["destination"] == FIRST.destination
    if fault in ("early", "slip", "blocked", "identity", "source", "base"):
        assert result["departures"] == 0


def test_assignment_and_occupancy():
    for change in (
        dict(mass_kg=0.0),
        dict(mass_kg=math.inf),
        dict(destination=FIRST.source),
        dict(stage=0),
        dict(revision=True),
    ):
        with pytest.raises(ValueError):
            replace(FIRST, **change)
    for bad in (
        [],
        [SECOND],
        [FIRST, FIRST],
        [FIRST, replace(SECOND, item=FIRST.item)],
    ):
        with pytest.raises(ValueError):
            DeliveryBook(bad)
    book = DeliveryBook([FIRST, SECOND])

    def begin(a):
        return book.begin(a.reference, 1, capacity_kg=0.25, grip="parallel")

    with pytest.raises(ValueError):
        begin(SECOND)
    with pytest.raises(ValueError):
        book.begin(FIRST.reference, 1, capacity_kg=0.17, grip="parallel")
    with pytest.raises(ValueError):
        book.begin(FIRST.reference, 1, capacity_kg=0.25, grip="other")
    r = begin(FIRST)
    with pytest.raises(AttributeError):
        r.order = SECOND
    r.stop("interrupted")
    for a in (FIRST, SECOND):
        with pytest.raises(ValueError):
            begin(a)


@pytest.mark.parametrize(
    "changes",
    [
        dict(stamp=Stamp(2, 100)),
        dict(stamp=Stamp(1, 101)),
        dict(stamp=Stamp(1, 40)),
        dict(bottom_m=math.nan),
        dict(drift_m=-1),
        dict(assignment="other"),
        dict(open=False),
        dict(load_n=-1.0),
        dict(video=1),
        dict(miss_m=math.nan),
        dict(referenced=False),
        dict(stopped=True),
        dict(sequence=False),
        dict(class_seen="wrong"),
        dict(left=True),
    ],
)
def test_bad_frame_latches(changes):
    r = new()
    x = sample(FIRST, "identify", 100, 1)
    assert r.apply(100, "identify", replace(x, **changes)) == "held"
    assert r.apply(100, "identify", x) == "held"
    assert r.receipt()["reason"]


def test_dropouts_have_explicit_deadline():
    r = new()
    r.apply(100, "identify", sample(FIRST, "identify", 100, 1))
    assert r.tick(199) == "grasp"
    assert r.tick(200) == "held"
    assert r.reason == "load_timeout"


def test_retention_rejects_repeated_images_or_bursts():
    for duplicate in (True, False):
        r = new()
        for ms, a, x in timeline(3):
            if a == "retain":
                for j in range(7):
                    obs = replace(
                        x,
                        sequence=x.sequence + j,
                        stamp=Stamp(1, ms if duplicate else ms + j),
                    )
                    r.apply(ms + j, a, obs)
                break
            r.apply(ms, a, x)
        if duplicate:
            assert r.phase == "held"
        else:
            assert r.phase == "retain"
            assert (
                r.apply(ms + 10, "depart", sample(FIRST, "depart", ms + 10, 89))
                == "held"
            )


@pytest.mark.parametrize(
    "action,change",
    [
        ("raising", dict(load_n=0.0)),
        ("lowering", dict(left=False)),
        ("lift", dict(bottom_m=0.03)),
        ("lower", dict(miss_m=None)),
        ("opening", dict(bottom_m=0.01)),
        ("travel", dict(drift_m=0.011)),
        ("verify", dict(assignment="new")),
    ],
)
def test_no_unobserved_intermediate_losses(action, change):
    r = new()
    rows = []
    for ms, a, x in timeline(5):
        if a == action:
            x = replace(x, **change)
        rows.append(frame(ms, a, x))
        r.apply(ms, a, x)
        if r.terminal:
            break
    assert r.phase == "held" and r.possession == "unknown"
    assert replay(FIRST, rows) == r.receipt()
