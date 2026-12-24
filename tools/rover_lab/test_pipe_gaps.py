import pytest

from pipe_gaps import split, shared
from receipt_timing import audit


def capture(lines, end=b"E,2,2,0\n"):
    return (
        b'{"format":"receipt-v1","run":"example","epoch":1,"period_ms":20,'
        b'"duration_ms":80,"first_by_ms":100,"clock":"common","rate_ppm":0}\n'
        b"S,0,0,100,40\n" + lines + end
    )


@pytest.mark.parametrize(
    "slot,issue,ready,arrival,stage",
    [
        (1, 20, 21, 39, None),
        (1, 20, 21, 40, "after_ready"),
        (1, 20, 41, 42, "during_job"),
        (2, 40, 42, 44, "by_issue"),
        (1, 20, 21, 60, "after_ready"),
    ],
)
def test_missed_stages(slot, issue, ready, arrival, stage):
    raw = capture(
        f"S,{slot},{issue * 1000000},{ready * 1000000},{issue + 40}\nR,0,2000\nR,{slot},{arrival * 1000000}\n".encode()
    )
    report = audit(raw)
    recovered = split(raw, report)
    assert recovered["by_stage"] == ({} if stage is None else {stage: 1})
    assert recovered["skipped"] == 2
    if stage is not None:
        event = recovered["events"][0]
        assert event["late_ns"] == (arrival - 40) * 1000000
        assert event["stale_itself"] == (arrival >= issue + 40)
        assert event["missing_slots"] == slot - 1


def test_shared_inclusive_gaps_and_duplicate_count():
    def gaps(*values):
        return dict(events=[dict(limit_ns=a, arrived_ns=b) for a, b in values])

    streams = {
        "a": gaps((1, 5), (2, 7), (10, 15)),
        "b": gaps((3, 3), (5, 11), (11, 13)),
    }
    assert shared(streams) == [
        dict(first_ns=3, last_ns=3, span_ns=0),
        dict(first_ns=5, last_ns=7, span_ns=2),
        dict(first_ns=10, last_ns=13, span_ns=3),
    ]
    assert shared({**streams, "c": gaps()}) == []
    with pytest.raises(ValueError):
        shared({"d": gaps((15, 14))})


def test_require_checked_order_for_attribution():
    raw = capture(b"R,0,500\nR,0,550\n", b"E,1,2,0\n")
    report = audit(raw)
    with pytest.raises(ValueError, match="ordered"):
        split(raw, report)
    with pytest.raises(ValueError, match="changed"):
        split(raw + b"\n", report)
