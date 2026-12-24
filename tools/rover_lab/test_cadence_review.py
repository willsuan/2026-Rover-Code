"""Replay an actual native time log separately from these synthetic clock checks."""

from dataclasses import replace

import numpy as np
import pytest

from rover_replay.guard import Report, VirtualSink, _Write
import cadence_review as c


def generated():
    rows = []
    pub = []
    gates = []
    rx = []
    last = 0
    for k in range(100):
        ns = k * c.DT
        flags = int(k % 5 == 0) + 2 * int(k % 2 == 0)
        if flags:
            pub.append((k, ns, ns + 600, flags, 0))
            last = k
        issue = ns + c.PHASE
        a = k - k % 5
        b = k - k % 2
        gates.append(
            (k, issue, issue + 100, issue + 500, last, a, a * c.DT, b, b * c.DT, 0, 0)
        )
        rx.append((k, issue + 10000))

    def add(key, values):
        rows.extend(",".join((key, *map(str, v))) for v in values)

    add("R", rx)

    def outcomes(key):
        add(
            "D",
            [
                (key, 0, 1, 5, 45, 1),
                (key, 1, 50, -1, 1000, 0),
                (key, 2, 100, -1, 1000, 0),
            ],
        )

    outcomes("pipe")
    add("P", pub)
    add("G", gates)
    outcomes("ready")
    rows.append("E,1,1,clean,60,100")
    return ("\n".join(rows) + "\n").encode()


@pytest.fixture
def record(tmp_path):
    path = tmp_path / "capture.csv"
    path.write_bytes(generated())
    return c.read(path)


def test_deadline_consumed_before_next_source(record):
    data = c.audit(record)
    assert data["pipe"]["forward"]["accepted"] == 1
    assert data["pipe"]["forward"]["diagnostic"]["miss"] == 19
    assert data["ready"]["local50"]["accepted"] == 50
    assert data["pipe"]["local100"]["diagnostic"]["miss"] == 0
    assert data["latency_ms"]["handoff"]["max"] == pytest.approx(0.0095)


@pytest.mark.parametrize(
    "fault",
    [
        "binding",
        "time",
        "sequence",
        "latch",
        "unexplained",
        "sensor",
        "skew",
        "status",
        "lost",
        "cut",
    ],
)
def test_inconsistent_receipts(record, fault):
    if fault == "binding":
        record.gates[30, 6] += 1
    if fault == "time":
        record.receipts[0, 1] = 0
    if fault == "sequence":
        record.published[1, 0] = 0
    if fault == "latch":
        record.gates[50, 9] = 1
    if fault == "unexplained":
        record.gates[40:, 9] = 1
    if fault == "sensor":
        record.gates[15, 7] = 10
    if fault == "skew":
        record.gates[0, 2] = c.DT
    if fault == "status":
        record.devices["pipe"]["local50"][0] = 48
    if fault == "lost":
        record.gates[4, -1] = 1
    if fault == "cut":
        record = replace(record, receipts=record.receipts[:-1])
    with pytest.raises(ValueError):
        c.audit(record)


def direct(gates, times, mode):
    # Scalar Python sink adjudicates the same preserved deadlines. Check
    # the order of faults separately from all-pairs timing diagnostics.
    sink = VirtualSink()
    sink.arm(990, 1, closes=2000, first_by=1130)
    last = -1
    n = 0
    expires = 130
    for g, at in zip(gates.tolist(), times.tolist(), strict=True):
        k, _, issued, _, _, drive, generated, sensor, captured, veto, _ = g
        now = 1000 + at // c.MS
        if veto:
            return [n, k, expires, 3]
        if (
            drive < 0
            or sensor < 0
            or (mode == "forward" and drive == last)
            or (mode == "local50" and k % 2)
        ):
            continue
        if sink.read(now).reason == "device_expired":
            return [n, k, expires, 1]
        expiry = min(
            generated // c.MS + 150, captured // c.MS + 100, issued // c.MS + 40, 1000
        )
        report = Report(
            1, 2 + drive // 5, drive % 1601 - 800, 0, 1000 + expiry, "eligible"
        )
        output = sink.apply(
            now,
            _Write(report, min(2000, 1150 + generated // c.MS), 1000 + issued // c.MS),
        )
        if not output.eligible:
            return [n, k, expires, 2]
        last = drive
        n += 1
        expires = expiry
    return [n, -1, expires, 0 if expires == 1000 else 4]


def test_scalar_endpoint_parity(record):
    rng = np.random.default_rng(23913)
    for n in range(100):
        g = record.gates.copy()
        if n % 3 == 1:
            g[rng.integers(5, 100) :, 9] = 1
        keep = rng.random(len(g)) > 0.12
        receipt = np.maximum.accumulate(
            record.receipts[:, 1] + rng.integers(0, 8 * c.MS, len(g))
        )
        if n % 2:
            receipt = np.maximum.accumulate(
                receipt + np.where(rng.random(len(g)) < 0.05, 90 * c.MS, 0)
            )
        for k in c.MODES:
            expected = direct(g[keep], receipt[keep], k)
            computed, _ = c.plan(g[keep], receipt[keep], 1, k)
            assert expected == computed


def test_exclusive_edge_and_empty_window(record):
    r = record.receipts[:, 1].copy()
    g = record.gates.copy()
    for offset, want in ((-1, 0), (0, 1), (1, 1)):
        r[1] = 45 * c.MS + offset
        z = c.plan(g[:2], r[:2], 1, "local100")[1]
        assert z["diagnostic"]["miss"] == want
    g[:, 5] = -1
    x, y = c.plan(g, r, 1, "forward")
    assert x == [0, -1, 130, 4] and y["diagnostic"]["n"] == 0


def test_union_of_late_intervals():
    u = c.intervals(np.array([5, 1, 3, 9]) * c.MS, np.array([8, 4, 6, 9]) * c.MS)
    assert u == dict(n=2, total_ms=7.0, worst_ms=7.0)


def test_framing_and_verification(tmp_path):
    f = tmp_path / "clock.csv"
    out = tmp_path / "report.json"
    f.write_bytes(generated())
    original = c.run(f, out)
    assert c.run(f, out, verify=True) == original
    out.write_bytes(b"{}")
    with pytest.raises(ValueError):
        c.run(f, out, verify=True)
    for value in (
        b"",
        generated()[:-1],
        generated() + b"R,0,0\n",
        generated().replace(b"R,0,", b"R,hello,"),
    ):
        f.write_bytes(value)
        with pytest.raises(ValueError):
            c.read(f)
