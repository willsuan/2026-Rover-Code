"""The latest frame can never erase a missing or adverse event interval."""

from dataclasses import replace
import pytest

from rover_replay.clock import Stamp
from rover_replay import passage as p


def trip(ticks=4):
    return p.Trip("segment-1", 6, 3, "solver-2ms", 2000, 2000 + ticks * 20, 24)


def record(t, k, bits=0):
    end = t.begin_ms + k * p.PERIOD_MS
    return p.Receipt(t, k, Stamp(t.epoch, end, 1), end + 8, p.FULL, bits, True)


def stop(t):
    return p.Terminal(
        t, Stamp(t.epoch, t.stop_ms, 1), t.stop_ms + 26, t.stop_ms + 78, True, False
    )


def review(t, changes=None, *, delay=26, out=None):
    monitor = p.Passage(t)
    for i in range(1, t.count + 1):
        item = record(t, i)
        if changes and i in changes:
            item = changes[i]
            if item == "skip":
                continue
        monitor.add(item)
    return monitor, monitor.close(
        stop(t) if out is None else out, now_ms=t.stop_ms + delay
    )


def test_complete_expires_on_the_oldest_remaining_constraint():
    t = trip()
    monitor, r = review(t)
    assert r.current(t, t.stop_ms + 26)
    assert not r.current(t, t.stop_ms + 25)
    assert not r.current(replace(t, generation=7), t.stop_ms + 26)
    assert r.expires_ms == t.stop_ms + 39 and not r.current(t, t.stop_ms + 39)
    assert r.current(t, t.stop_ms + 38)
    with pytest.raises(ValueError):
        monitor.add(record(t, 1))
    with pytest.raises(ValueError):
        monitor.close(stop(t), now_ms=t.stop_ms + 30)
    assert review(t, delay=39)[1].reason == "stale_review"
    earlier = replace(stop(t), expires_ms=t.stop_ms + 28)
    assert review(t, out=earlier, delay=28)[1].reason == "stale_review"


@pytest.mark.parametrize("tap", range(p.SAMPLES))
def test_no_unreported_substep(tap):
    t = trip()
    _, r = review(t, {2: record(t, 2, 1 << tap)})
    assert (
        r.reason == "route_event" and r.received == 2 and r.event_ms == 2020 + 2 * tap
    )
    assert not r.current(t, 2106)
    _, r = review(t, {2: replace(record(t, 2), sampled=p.FULL ^ (1 << tap))})
    assert r.reason == "event_coverage"


def test_combined_scene_43_rear_link_hit_regression():
    # Reconstruct the temporal pattern in the confirmed-arrival archive.
    # One rear-right-link hit 5.708 s into the drive. The 20 ms endpoint
    # is quiet. Integration tests re-check the full simulated payload.
    t = trip(410)
    idx = 5708 // 20 + 1
    event = record(t, idx, 1 << (5708 % 20 // 2))
    assert not event.events & (1 << 10)
    _, r = review(t, {idx: event})
    assert r.reason == "route_event" and r.event_ms == t.begin_ms + 5708
    assert r.received == idx and not r.current(t, t.stop_ms + 26)
    assert review(t)[1].current(t, t.stop_ms + 26)


@pytest.mark.parametrize(
    "bad",
    [
        lambda r: replace(r, trip=replace(r.trip, generation=7)),
        lambda r: replace(r, trip=replace(r.trip, source="other")),
        lambda r: replace(r, trip=replace(r.trip, run="other")),
        lambda r: replace(r, end=replace(r.end, epoch=4)),
        lambda r: replace(r, end=replace(r.end, ms=r.end.ms + 1)),
        lambda r: replace(r, sequence=r.sequence - 1),
        lambda r: replace(r, received_ms=r.end.ms),
        lambda r: replace(r, received_ms=r.end.ms + 39),
        lambda r: replace(r, sampled=1 << 10),
        lambda r: replace(r, healthy=False),
        lambda r: replace(r, healthy=1),
        lambda r: replace(r, events=1 << 11),
        lambda r: replace(r, sampled=p.FULL - 1, events=1),
        lambda r: replace(r, events=-1),
        lambda r: replace(r, sequence=True),
        lambda r: None,
    ],
)
def test_late_out_of_order_missing_and_cross_run_reports_latch(bad):
    t = trip()
    assert review(t, {2: bad(record(t, 2))})[1].reason
    assert review(t, {2: "skip"})[1].reason == "event_order"
    assert review(t, {4: "skip"})[1].reason == "incomplete_route"


def test_wrong_interval_or_stop_history():
    t = trip()
    for new in [
        dict(run="new"),
        dict(marker=5),
        dict(generation=7),
        dict(stop_ms=t.stop_ms + 20),
    ]:
        assert review(t, out=stop(replace(t, **new)))[1].reason == "stop_binding"
    for changes in [
        dict(held=True),
        dict(indicated=False),
        dict(indicated=1),
        dict(observed=Stamp(3, t.stop_ms - 1)),
        dict(checked_ms=t.stop_ms - 1),
        dict(checked_ms=t.stop_ms + 27),
    ]:
        assert review(t, out=replace(stop(t), **changes))[1].reason
    with pytest.raises(ValueError):
        replace(t, begin_ms=2001)
    with pytest.raises(ValueError):
        replace(t, epoch=0)
