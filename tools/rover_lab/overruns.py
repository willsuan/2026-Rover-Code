"""Explain observed timing misses from recorded intervals, without guessing OS causes."""

from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np

from check_load import check
from load_replay import NS
from rover_replay.records import canonical, seal


def analyze_trace(trace, period_ms, count):
    """Account for each skipped release and late completion against its own deadline."""
    period = period_ms * NS
    slots, start, end, _ = trace.T
    misses = []

    def reason(slot, kind, previous, dispatch, complete):
        released = int(slot) * period
        deadline = released + period
        busy = min(period, max(0, previous - released))
        if kind == "skipped":
            cause = (
                "prior_work"
                if busy == period
                else "between_jobs"
                if busy == 0
                else "mixed"
            )
        else:
            cause = (
                "work_exceeds_period" if complete - dispatch > period else "late_start"
            )
        return dict(
            slot=int(slot),
            kind=kind,
            release_ms=released / NS,
            prior_overlap_ms=busy / NS,
            next_start_delay_ms=None
            if dispatch is None
            else (dispatch - released) / NS,
            late_by_ms=None if complete is None else (complete - deadline) / NS,
            cause=cause,
        )

    for k in np.flatnonzero(end > (slots + 1) * period):
        misses.append(
            reason(
                slots[k],
                "late",
                int(end[k - 1]) if k else 0,
                int(start[k]),
                int(end[k]),
            )
        )
    for i in np.setdiff1d(np.arange(count), slots, assume_unique=True):
        k = int(np.searchsorted(slots, i))
        misses.append(
            reason(
                i,
                "skipped",
                int(end[k - 1]) if k else 0,
                int(start[k]) if k < len(slots) else None,
                None,
            )
        )
    response = (end - slots * period) / NS
    return dict(
        longest_response_ms=float(max(response)),
        p999_response_ms=float(np.percentile(response, 99.9)),
        minimum_slack_ms=period_ms - float(max(response)),
        max_gap_ms=float(max(np.diff(start), default=0)) / NS,
        misses=sorted(misses, key=lambda v: v["slot"]),
    )


def analyze(folder):
    checks = check(folder)
    meta = json.loads((folder / "summary.json").read_bytes())
    jobs = {}
    for name, row in meta["jobs"].items():
        trace = np.load(folder / (name + ".npy"), allow_pickle=False)
        jobs[name] = analyze_trace(trace, row["period_ms"], row["scheduled"])
        jobs[name]["phase_ms"] = checks["phase_ms"][name]
        for event in jobs[name]["misses"]:
            event["common_release_ms"] = jobs[name]["phase_ms"] + event["release_ms"]
        if len(jobs[name]["misses"]) != row["skipped"] + row["late"]:
            raise ValueError("accounting")
    return dict(
        scope=checks["scope"],
        timing_clean=checks["timing_clean"],
        totals=checks["totals"],
        jobs=jobs,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = analyze(args.folder)
    if args.output:
        seal(args.output, canonical(result) + b"\n")
    print(canonical(result).decode())


if __name__ == "__main__":
    main()
