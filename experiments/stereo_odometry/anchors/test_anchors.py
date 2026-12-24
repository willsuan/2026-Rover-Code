"""Delayed fixes, causal corrections, bounded sensor state and disjoint scoring."""

from dataclasses import replace
import math

import numpy as np
import pytest
from rover_replay.records import canonical
from . import alignment as A, stream as S, present as P, trials as T, score as Q

SOURCE = S.Source(4, "left", "launch", "fixture")
SEC = S.SECOND


def sample():
    return S.Point(SOURCE, 1, SEC, SEC + 500000, 1.35, 0.12, 0.08)


def test_delayed_translation_is_not_the_now_position():
    view = S.Register("last", SOURCE, 0)
    early = view.push(1, SEC, 1 + 0j)
    assert early.local == early.estimated and early.last_fix_us is None
    fix = sample()
    result = view.push(2, 2 * SEC, 2 + 0j, [fix])
    assert result.local == 2 and result.estimated == pytest.approx(2.35 + 0.12j)
    assert result.last_fix_us == SEC and result.reasons == ("used",)
    assert early.estimated == early.local == 1
    assert view.push(3, 3 * SEC, 3 + 0j, [fix]).reasons == ("order",)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (dict(source=replace(SOURCE, epoch=5)), "identity"),
        (dict(source=replace(SOURCE, datum="other")), "identity"),
        (dict(source=replace(SOURCE, receiver="same-camera")), "identity"),
        (dict(index=2), "missing_capture"),
        (dict(capture_us=SEC + 1), "missing_capture"),
        (dict(receipt_us=2 * SEC + 1), "future"),
        (dict(receipt_us=SEC - 1), "future"),
        (dict(sigma_m=0.0), "quality"),
    ],
)
def test_unusable_position_keeps_local_and_map(change, expected):
    reg = S.Register("recursive", SOURCE, 0)
    reg.push(1, SEC, 1 + 0j)
    out = reg.push(2, 2 * SEC, 1.5 + 0j, [replace(sample(), **change)])
    assert (
        out.reasons == (expected,) and out.displaced_m == 0 and out.last_fix_us is None
    )


def test_transport_expiry_and_no_rejoin_after_discontinuity():
    reg = S.Register("last", SOURCE, 0)
    reg.push(1, SEC, 1 + 0j)
    stale = replace(sample(), receipt_us=3 * SEC)
    assert reg.push(2, 3 * SEC, 2 + 0j, [stale]).reasons == ("expired",)
    with pytest.raises(ValueError, match="disconnected"):
        reg.push(4, 4 * SEC, 2 + 0j)
    with pytest.raises(ValueError, match="interrupted"):
        reg.push(3, 4 * SEC, 2 + 0j)


@pytest.mark.parametrize("method", ["recursive", "heading", "scaled", "rigid"])
def test_jump_does_not_move_good_history(method):
    reg = S.Register(method, SOURCE, 0)
    reg.push(1, SEC, 1 + 0j)
    jump = replace(sample(), east=5.0)
    result = reg.push(2, 2 * SEC, 1.5 + 0j, [jump])
    assert result.reasons == ("innovation",) and result.last_fix_us is None
    follow = replace(
        sample(), index=2, capture_us=2 * SEC, receipt_us=3 * SEC, east=1.51, north=0.02
    )
    new = reg.push(3, 3 * SEC, 2 + 0j, [follow])
    assert new.reasons == ("used",)
    assert abs(new.estimated - 2) < 0.05
    assert np.linalg.eigvalsh(reg.map.p).min() >= -1.0e-12


@pytest.mark.parametrize("method", ["recursive", "heading", "scaled", "rigid"])
def test_observable_rotation_converges_and_memory_is_bounded(method):
    reg = S.Register(method, SOURCE, 0)
    slope = A.rotation(0.045) * (1.015 if method in ("recursive", "scaled") else 1.0)
    for i in range(1, 150):
        z = complex(0.25 * i, 0.4 * math.sin(i * 0.28))
        events = []
        if i % 7 == 0:
            y = slope * z
            events = [S.Point(SOURCE, i, SEC * i, SEC * i, y.real, y.imag, 0.03)]
        result = reg.push(i, SEC * i, z, events)
    assert abs(result.transform.slope - slope) < 0.001
    assert abs(result.estimated - slope * z) < 0.004
    assert len(reg.map.recent) <= 8 and len(reg.pending) <= 7


def test_stationary_fixes_do_not_observe_heading():
    tie = A.Tie(0, 0.0, 0j, 0j, 0.08)
    base = A.Transform(A.rotation(0.05), 0.3j)
    for scale in (True, False):
        t = A.fit([tie, replace(tie, us=200, target=0.1j)], scale, base)
        assert t.slope == base.slope and abs(t.offset) < 0.1


def fake():
    stamps = [SEC * i for i in range(231)]
    target = np.column_stack((np.arange(len(stamps)) * 0.1, np.zeros(len(stamps))))
    given, held = P.partition(stamps, target)
    return dict(
        times=stamps,
        available=len(stamps),
        local=target.tolist(),
        given=given,
        scope="test",
        route=22,
    ), held


def test_reference_removed_and_never_used_for_schedule():
    doc, held = fake()
    ref = dict(
        format="withheld-camera-positions-1",
        input="input",
        route=22,
        scope="test",
        values=held,
    )
    ids, values = Q.reference(canonical(ref), doc, "input")
    assert len(values) + len(doc["given"]["indices"]) + 1 == len(doc["times"])
    assert not set(ids) & set(doc["given"]["indices"])
    changes = held["xy"][0][0] + 10.0
    held["xy"][0][0] = changes
    events = T.draw(doc, 87, "primary")
    held["indices"][0] = doc["given"]["indices"][1]
    assert events == T.draw(doc, 87, "primary")
    with pytest.raises(ValueError, match="overlapping"):
        Q.reference(canonical(ref), doc, "input")


def test_no_lookahead_and_matched_fault_schedule():
    doc, _ = fake()
    events = T.draw(doc, 873733, "primary")
    bad = T.draw(doc, 873733, "outlier")
    lost = T.draw(doc, 873733, "outage")
    late = T.draw(doc, 873733, "expired")
    assert [x.index for x in events] == [x.index for x in bad]
    assert bad[:4] == events[:4] and bad[4] != events[4] and set(lost) < set(events)
    assert all(p.capture_us <= doc["times"][-1] - 30 * SEC for p in events)
    for k in A.METHODS:
        a = T.observe(doc, events, k)[0]
        b = T.observe(doc, bad, k)[0]
        first = np.searchsorted(doc["times"], bad[4].receipt_us)
        np.testing.assert_array_equal(a[:first], b[:first])
        info = T.observe(doc, late, k)[1]
        assert info["counts"]["expired"] == len(events) // 3


def test_motion_diagnostic_excludes_designated_opportunities():
    from . import outage

    doc, held = fake()
    ids = np.asarray(held["indices"])
    truth = np.array(held["xy"])
    stats, at = outage.indices(doc, ids, truth, 873733)
    assert stats["first"] < stats["last"] and stats["seconds"] >= 90
    assert not set(ids[list(at.values())]) & set(doc["given"]["indices"])
    assert "10" in at and "25" not in at and "50" not in at
    assert ids[at["last"]] == stats["last"]
    assert 10 <= np.linalg.norm(truth[at["10"]] - truth[ids == stats["first"]]) < 10.11
