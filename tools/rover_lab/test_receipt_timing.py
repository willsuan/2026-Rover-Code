import pytest

from receipt_timing import audit, canonical, NS


def capture(
    arrivals=(1, 21, 41),
    issues=(0, 20, 40),
    *,
    header=None,
    anchors=(),
    order=None,
    ttl=40,
):
    h = dict(
        format="receipt-v1",
        run="drive",
        epoch=1,
        period_ms=20,
        duration_ms=60,
        first_by_ms=100,
        clock="bracketed" if anchors else "common",
        rate_ppm=0,
    )
    h.update(header or {})
    sends = [
        f"S,{i},{int(t * NS)},{int(t * NS) + 100},{int(t) + ttl}"
        for i, t in enumerate(issues)
        if t is not None
    ]
    obs = [
        f"R,{i},{int(t * NS)}"
        for i, t in zip(order if order is not None else range(len(arrivals)), arrivals)
    ]
    pairs = [f"T,{int(t * NS)},{int(a * NS)},{int(b * NS)}" for t, a, b in anchors]
    rows = [
        canonical(h).decode(),
        *sends,
        *obs,
        *pairs,
        f"E,{len(sends)},{len(obs)},{len(pairs)}",
    ]
    return ("\n".join(rows) + "\n").encode()


def test_latency_budget_and_early_deadlines():
    a = audit(capture())
    assert a["complete_and_within_bounds"]
    assert a["admitted_before_inhibit"] == 3
    assert a["delivery_upper_ns"]["p99"] == NS - 100
    assert a["margin_lower_ns"]["min"] == 19 * NS
    assert audit(capture(ttl=21))["first_problem"] == {"slot": 1, "reason": "miss"}
    assert audit(capture(header={"first_by_ms": 1}))["admitted_before_inhibit"] == 0
    assert audit(capture((1, 40, 41)))["admitted_before_inhibit"] == 1
    assert audit(capture((1, 21, 60)))["admitted_before_inhibit"] == 2


def test_cross_clock_uncertainty_straddling_expiry_cannot_pass():
    anchors = ((10, 0, 1), (110, 100, 101))
    uncertain = audit(capture((11, 49, 51), anchors=anchors))
    assert uncertain["first_problem"] == dict(slot=1, reason="ambiguous")
    assert uncertain["admitted_before_inhibit"] == 1
    assert uncertain["margin_lower_ns"]["min"] == 0
    assert uncertain["uncertainty_ns"]["max"] == NS
    assert not uncertain["complete_and_within_bounds"]
    assert audit(capture((11, 48, 51), anchors=anchors))["complete_and_within_bounds"]
    assert (
        audit(capture((11, 50, 51), anchors=anchors))["first_problem"]["reason"]
        == "miss"
    )


def test_missing_partial_duplicate_and_late_reordered_data():
    a = audit(capture((1, 21)))
    assert a["lost"] == 1 and a["skipped"] == 0
    assert a["first_problem"] is None and not a["complete_and_within_bounds"]
    a = audit(capture((1,), issues=(0, None, 40)))
    assert a["skipped"] == a["lost"] == 1
    assert a["first_problem"]["reason"] == "uncovered_tail"
    assert audit(capture(()))["issues"] == dict(no_receipt=1)
    a = audit(capture((1, 2, 21, 41), order=(0, 0, 1, 2)))
    assert a["admitted_before_inhibit"] == 1 and a["issues"] == dict(duplicate=1)
    a = audit(capture((21, 22, 43), order=(1, 0, 2)))
    assert a["issues"] == dict(out_of_order=1)
    assert a["admitted_before_inhibit"] == 1


@pytest.mark.parametrize(
    "bad",
    [
        capture()[:-1],
        capture()[:-8],
        capture() + b"E,3,3,0\n",
        capture().replace(b"E,3,3", b"E,2,3"),
        capture().replace(b"S,0", b"S,1"),
        capture(ttl=41),
        capture((1, 2, 3)),
        capture((1, 21, 20)),
        capture((1, 21), issues=(0, None, 40)),
        capture(header={"unknown": 0}),
        capture(header={"rate_ppm": True}),
        capture(header={"period_ms": 21}),
        capture(anchors=((0, 0, 1), (2, 2, 3))),
        capture(header={"clock": "common"}, anchors=((0, 0, 1), (2, 2, 3))),
    ],
)
def test_fail_on_inconsistent_evidence(bad):
    with pytest.raises(ValueError):
        audit(bad)
