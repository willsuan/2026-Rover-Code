"""Review a passive writer/receiver capture. No ROS, command or device interface."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re

import numpy as np

from rover_replay.brackets import ClockBrackets
from rover_replay.records import canonical, digest, identifier, natural, parse, seal
from writer_budget import LIMIT_MS, NS


HEADER = {
    "format",
    "run",
    "epoch",
    "period_ms",
    "duration_ms",
    "first_by_ms",
    "clock",
    "rate_ppm",
}
FIELDS = {b"S": 4, b"R": 2, b"T": 3, b"E": 3}
INTEGER = re.compile(rb"0|[1-9][0-9]{0,18}")


def read(raw):
    """Read one capture. The terminal count record distinguishes truncation."""
    if len(raw) > 192 * 1024**2 or not raw.endswith(b"\n"):
        raise ValueError("oversized or unterminated capture")
    line, rest = raw.split(b"\n", 1)
    h = parse(line)
    if (
        type(h) is not dict
        or set(h) != HEADER
        or h["format"] != "receipt-v1"
        or h["clock"] not in ("common", "bracketed")
    ):
        raise ValueError("capture header")
    identifier(h["run"])
    natural(h["epoch"], 1)
    natural(h["first_by_ms"], 1, 150)
    natural(h["rate_ppm"], 0, 100000)
    period = natural(h["period_ms"], 1, 1000)
    duration = natural(h["duration_ms"], period, 7_200_000)
    if duration % period or duration // period > 720000:
        raise ValueError("schedule")
    count = duration // period
    sends, received, anchors = {}, [], []
    previous_end = last_arrival = 0
    last_slot = -1
    closed = False
    for row in rest.splitlines():
        tag, *fields = row.split(b",")
        if (
            closed
            or FIELDS.get(tag) != len(fields)
            or not all(INTEGER.fullmatch(v) for v in fields)
        ):
            raise ValueError("capture record")
        values = tuple(natural(int(v)) for v in fields)
        if tag == b"E":
            if values != (len(sends), len(received), len(anchors)):
                raise ValueError("capture counts")
            closed = True
        elif tag == b"T":
            anchors.append(values)
        elif tag == b"R":
            slot, arrival = values
            if arrival < last_arrival or slot >= count or len(received) >= 2 * count:
                raise ValueError("receipt order or range")
            received.append(values)
            last_arrival = arrival
        else:
            slot, issued, ready, expires_ms = values
            if (
                not last_slot < slot < count
                or issued // (period * NS) != slot
                or not previous_end <= issued <= ready
                or not issued // NS < expires_ms <= issued // NS + LIMIT_MS
            ):
                raise ValueError("sender schedule or deadline")
            sends[slot] = issued, ready, expires_ms * NS
            last_slot = slot
            previous_end = ready
    if not closed:
        raise ValueError("missing terminal count")
    clock = None
    if h["clock"] == "bracketed":
        clock = ClockBrackets(h["epoch"], anchors, rate_ppm=h["rate_ppm"])
    elif anchors or h["rate_ppm"]:
        raise ValueError("common clock must share a single timebase")
    return h, sends, received, clock


def summary(values):
    if not values:
        return None
    quantiles = np.percentile(
        np.array(values, dtype=np.int64), (50, 95, 99), method="higher"
    )
    return dict(
        min=min(values),
        median=int(quantiles[0]),
        p95=int(quantiles[1]),
        p99=int(quantiles[2]),
        max=max(values),
    )


def audit(raw):
    h, sends, received, clock = read(raw)
    scheduled = h["duration_ms"] // h["period_ms"]
    end = h["duration_ms"] * NS
    deadline = h["first_by_ms"] * NS
    previous_slot = previous_issue = -1
    seen = set()
    issues = Counter()
    first = None
    delivery, elapsed, uncertainty, slack = [], [], [], []
    admitted = 0

    def flag(kind, slot):
        nonlocal first
        issues[kind] += 1
        if first is None:
            first = dict(reason=kind, slot=slot)

    for slot, tick in received:
        if slot not in sends:
            raise ValueError("receipt without sender evidence")
        issued, ready, expires = sends[slot]
        low, high = clock.interval(h["epoch"], tick) if clock else (tick, tick)
        if high < ready:
            raise ValueError("receipt precedes send")
        # A reception is causally downstream of its own measured send.
        low = max(low, ready)
        uncertainty.append(high - low)
        delivery.append(high - ready)
        elapsed.append(high - issued)
        if slot in seen:
            flag("duplicate", slot)
            continue
        seen.add(slot)
        if slot < previous_slot:
            flag("out_of_order", slot)
            continue
        if issued // NS <= previous_issue:
            flag("repeated_issue_tick", slot)
        limit = min(deadline, expires, end)
        slack.append(limit - high)
        if low >= limit:
            flag("miss", slot)
        elif high >= limit:
            flag("ambiguous", slot)
        if first is None:
            admitted += 1
        # Later opportunities are only diagnostic after the first trip.
        deadline, previous_slot, previous_issue = expires, slot, issued // NS
    if not seen:
        flag("no_receipt", None)
    elif deadline < end:
        flag("uncovered_tail", None)
    return dict(
        scope="passive-timing-only",
        capture_sha256=digest(raw),
        header=h,
        scheduled=scheduled,
        skipped=scheduled - len(sends),
        sent=len(sends),
        lost=len(sends) - len(seen),
        observed=len(received),
        admitted_before_inhibit=admitted,
        first_problem=first,
        issues=dict(issues),
        complete_and_within_bounds=(first is None and len(seen) == scheduled),
        uncertainty_ns=summary(uncertainty),
        delivery_upper_ns=summary(delivery),
        issue_to_receipt_upper_ns=summary(elapsed),
        margin_lower_ns=summary(slack),
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--strict",
        action="store_true",
        help="fail on any loss, skip, ambiguity or violation",
    )
    a = p.parse_args()
    report = audit(a.capture.read_bytes())
    data = canonical(report)
    if a.output:
        seal(a.output, data + b"\n")
    print(data.decode())
    if a.strict and not report["complete_and_within_bounds"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
