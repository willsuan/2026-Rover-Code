"""Where did each common-clock pipe update miss its exclusive deadline?"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from pipe_compare import verify
from receipt_timing import read, NS
from rover_replay.records import canonical, digest, seal


def split(raw, report):
    """Only simple in-order common-clock streams. Losses and skips stay visible."""
    if report["capture_sha256"] != digest(raw):
        raise ValueError("capture changed")
    h, sends, receipts, clock = read(raw)
    if clock is not None:
        raise ValueError("a shared clock is required")
    deadline = h["first_by_ms"] * NS
    end = h["duration_ms"] * NS
    old = -1
    events = []
    for slot, observed in receipts:
        if slot <= old or slot not in sends:
            raise ValueError("ordered observations required")
        issue, ready, expires = sends[slot]
        if observed < ready:
            raise ValueError("impossible receipt time")
        bound = min(deadline, expires, end)
        if observed >= bound:
            phase = (
                "by_issue"
                if issue >= bound
                else "during_job"
                if ready >= bound
                else "after_ready"
            )
            events.append(
                dict(
                    previous=old if old >= 0 else None,
                    slot=slot,
                    missing_slots=slot - old - 1,
                    limit_ns=bound,
                    issued_ns=issue,
                    ready_ns=ready,
                    arrived_ns=observed,
                    late_ns=observed - bound,
                    stage=phase,
                    stale_itself=observed >= expires,
                )
            )
        old = slot
        deadline = expires
    if len(events) != report["issues"].get("miss", 0):
        raise ValueError("inconsistent missed opportunities")
    return dict(
        sent=len(sends),
        observed=len(receipts),
        lost=report["lost"],
        skipped=report["skipped"],
        misses=len(events),
        first=report["first_problem"],
        by_stage=dict(Counter(e["stage"] for e in events)),
        stale_itself=sum(e["stale_itself"] for e in events),
        latest_ns=max((e["late_ns"] for e in events), default=None),
        events=events,
    )


def shared(results):
    """Union gaps per observer then intersect the unions without rounding.

    Endpoints are inclusive at integer nanosecond resolution. A miss at
    equality is a single instant. Count its elapsed duration as zero.
    """
    if not results:
        raise ValueError("no timing streams")
    changes = {}
    for name, r in results.items():
        for e in r["events"]:
            a, b = e["limit_ns"], e["arrived_ns"]
            if b < a:
                raise ValueError("reversed timing interval")
            changes.setdefault(a, Counter())[name] += 1
            changes.setdefault(b + 1, Counter())[name] -= 1
    rows = []
    active = Counter()
    start = None
    for t, delta in sorted(changes.items()):
        active.update(delta)
        all_present = all(active[k] > 0 for k in results)
        if all_present and start is None:
            start = t
        elif not all_present and start is not None:
            rows.append(dict(first_ns=start, last_ns=t - 1, span_ns=t - 1 - start))
            start = None
    return rows


def analyze(folder):
    # Recompute the original audits first. Require each trace to still
    # have the checked digest when reading exact timestamps for attribution.
    receipt = verify(folder)
    reports = receipt["reports"]
    entries = {
        name: split((folder / (name + ".txt")).read_bytes(), values)
        for name, values in reports.items()
    }
    overlap = shared(entries)
    return dict(
        scope="common-host-pipe-lateness",
        hardware_evidence=False,
        receipt_sha256=digest(canonical(receipt)),
        seconds=receipt["seconds"],
        fault=receipt["fault"],
        streams=entries,
        simultaneous_intervals=len(overlap),
        simultaneous_span_ns=sum(row["span_ns"] for row in overlap),
        overlaps=overlap,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    out = analyze(args.folder)
    recorded = canonical(out) + b"\n"
    if args.verify:
        if args.output.read_bytes() != recorded:
            raise ValueError("handoff analysis changed")
    else:
        seal(args.output, recorded)
    print(digest(recorded), out["simultaneous_intervals"], out["simultaneous_span_ns"])
    for name, values in out["streams"].items():
        values.pop("events")
        print(name, values)


if __name__ == "__main__":
    main()
