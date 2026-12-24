"""Localize timeout opportunities on one recorded clock, after checking the traces."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np

import paired_timing
import native_timing
from load_replay import NS
from rover_replay.records import canonical, digest, natural, parse, seal
from writer_budget import LIMIT_MS, window


def explain(trace, delay_us=0):
    """Describe each pair with a deadline miss on the recorded integer timebase.

    Fixed delay puts every arrival in order. The previous writer's lease began
    at issue, so processing on BOTH sides of a release interval matters.
    A later pair after a trip is only diagnostic. No grant is renewed here.
    """
    replay = window(trace, delay_us)
    slots, starts, ends, _ = trace.T
    arrivals = ends + delay_us * 1000
    expiry = starts[:-1] // NS + LIMIT_MS
    gap = arrivals[1:] - starts[:-1]
    missed = np.flatnonzero(arrivals[1:] // NS >= expiry)
    events = []
    for i in missed:
        dispatch = starts[i + 1]
        previous = int(ends[i] - starts[i])
        between = int(dispatch - ends[i])
        current = int(ends[i + 1] - dispatch)
        events.append(
            dict(
                from_slot=int(slots[i]),
                to_slot=int(slots[i + 1]),
                skipped=int(slots[i + 1] - slots[i] - 1),
                expires_ms=int(expiry[i]),
                arrival_ms=int(arrivals[i + 1] // NS),
                elapsed_ns=int(gap[i]),
                previous_job_ns=previous,
                between_jobs_ns=between,
                current_job_ns=current,
                delay_ns=delay_us * 1000,
                at_dispatch=bool(dispatch // NS >= expiry[i]),
                at_finish=bool(ends[i + 1] // NS >= expiry[i]),
            )
        )
    # For an unknown fractional tick phase, the largest tick difference
    # equals ceil(elapsed / NS). Equality to the limit always fails.
    headroom = (LIMIT_MS - 1) * NS - int((ends[1:] - starts[:-1]).max())
    return dict(
        admitted_before_inhibit=replay["admitted_before_inhibit"],
        first_rejected_slot=replay["first_rejected_slot"],
        duplicate_issue_ms=replay["duplicate_issue_ms"],
        expired_on_arrival=replay["expired_on_arrival"],
        gaps=len(events),
        expired_by_next_dispatch=sum(e["at_dispatch"] for e in events),
        expired_during_next_job=sum(
            e["at_finish"] and not e["at_dispatch"] for e in events
        ),
        expired_during_delivery=sum(not e["at_finish"] for e in events),
        guaranteed_gap_budget_ns=headroom,
        issue_separation_ns=int(np.diff(starts).min()),
        events=events,
    )


def coincidences(events):
    """Union per writer, then intersect writers at inclusive integer ticks.

    A miss at exactly the expiry tick counts even if no full tick was lost.
    Adjacent events and overlaps due to one long job count once per writer.
    """
    deltas = {}
    for name, rows in events.items():
        for row in rows:
            a = natural(row["expires_ms"])
            b = natural(row["arrival_ms"], a)
            for t, change in ((a, 1), (b + 1, -1)):
                changes = deltas.setdefault(t, {})
                changes[name] = changes.get(name, 0) + change
    result = []
    active = {name: 0 for name in events}
    for time, delta in sorted(deltas.items()):
        before = sorted(k for k, v in active.items() if v)
        for name, change in delta.items():
            active[name] += change
        after = sorted(k for k, v in active.items() if v)
        if before == after:
            continue
        if before:
            result[-1]["last_ms"] = time - 1
        if after:
            result.append(dict(first_ms=time, writers=after))
    return result


def compare(traces, delay_us):
    arms = {k: explain(v, delay_us) for k, v in traces.items()}
    segments = coincidences({k: v["events"] for k, v in arms.items()})
    all_writers = [r for r in segments if len(r["writers"]) == len(arms)]
    return dict(
        delay_us=delay_us,
        writers=arms,
        all_writers_intervals=len(all_writers),
        all_writers_ticks=sum(r["last_ms"] - r["first_ms"] + 1 for r in all_writers),
        overlap=segments,
    )


def analyze(folder):
    report = (folder / "comparison.json").read_bytes()
    receipt = parse(report)
    scope = receipt["scope"]
    variants = {
        "paired-cpu-only": paired_timing.ARMS,
        "native-timing-cpu-only": native_timing.VARIANTS,
    }.get(scope)
    if not variants or receipt["workers"] != 7:
        raise ValueError("unknown timing workload")
    checked = paired_timing.review(folder, receipt["seconds"], variants=variants)
    if receipt["shared_phase_ms"] != paired_timing.load.SPREAD or canonical(
        receipt["measured"]
    ) != canonical(checked):
        raise ValueError("timing receipt")
    traces = {}
    for name, _, _ in variants:
        data = (folder / name / "lease.npy").read_bytes()
        if digest(data) != checked["arms"][name]["timing"]["trace_sha256"]:
            raise ValueError("changed timing trace")
        traces[name] = np.load(io.BytesIO(data), allow_pickle=False)
    return dict(
        scope="recorded-writer-intervals",
        source=scope,
        receipt_sha256=digest(report),
        seconds=receipt["seconds"],
        hardware_evidence=False,
        writer_timeout_ms=LIMIT_MS,
        scenarios=[compare(traces, delay) for delay in (0, 2000, 5000)],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.folder)
    if args.output:
        seal(args.output, canonical(result) + b"\n")
    for row in result["scenarios"]:
        del row["overlap"]
        for arm in row["writers"].values():
            del arm["events"]
    print(canonical(result).decode())


if __name__ == "__main__":
    main()
