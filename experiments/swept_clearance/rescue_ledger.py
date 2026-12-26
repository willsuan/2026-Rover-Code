"""Verify conditional gains without imputing outcomes on unchanged roads."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from io import StringIO
from pathlib import Path

import numpy as np
from rover_replay.records import digest

from . import ledger


HERE = ledger.HERE / "conditional"
BLOCKS = {"E": (983341, 256), "F": (983359, 256)}
POLICIES = ("swept", "earlier_if_available", "fallback", "strict", "search")
DETAILS = ("shaft_m", "tire_m", "allowance_m", "support", "demand_m", "end_m", "hit_ms")
HEADER = (
    "block",
    "seed",
    "index",
    "original_reason",
    "decision",
    "candidates",
    "geometry_pass",
    "supported",
    *POLICIES,
    *DETAILS,
)


def validate(row):
    tried, feasible, observed = map(
        int, (row["candidates"], row["geometry_pass"], row["supported"])
    )
    if not 0 <= observed <= feasible <= tried:
        raise ValueError("inconsistent search counts")
    reason = row["decision"]
    if not row["original_reason"]:
        if reason != "unchanged" or tried or any(row[k] for k in POLICIES + DETAILS):
            raise ValueError("outcome on an unsimulated request")
        return
    if row["swept"] != "decline" or any(row[k] not in ledger.STATUS for k in POLICIES):
        raise ValueError("missing conditional outcome")
    if reason == "released":
        if not observed or row["fallback"] != "decline" or row["search"] == "decline":
            raise ValueError("different release history")
        if (ledger.stamp(row["hit_ms"]) is not None) != row["search"].endswith(
            "strike"
        ):
            raise ValueError("inconsistent incident time")
        shaft, tire, allowance, support, demand, end = [
            float(row[k]) for k in DETAILS[:-1]
        ]
        if not (
            np.isfinite([shaft, tire, allowance, support, demand, end]).all()
            and min(shaft, tire + 0.100) >= 0.020 + allowance
            and allowance >= 0
            and 0.48 <= support <= 1
            and 0 < demand <= 0.915 * 6.2
            and end >= 0
        ):
            raise ValueError("different independent veto")
        strict = row["search"] if tire >= 0.012 and tire > allowance else "decline"
        if row["strict"] != strict:
            raise ValueError("different strict outcome")
    else:
        expected = row["earlier_if_available"] if reason == "fallback" else "decline"
        if any(row[k] for k in DETAILS) or any(
            row[k] != expected for k in ("strict", "fallback", "search")
        ):
            raise ValueError("changed retained outcome")


def summarize(rows):
    active = [r for r in rows if r["original_reason"]]

    def delta(population, name):
        # Blank outcomes on unchanged roads are both false for every
        # indicator. They contribute only to the difference, never a rate.
        return ledger.comparison(
            [dict(a=r["search"], b=r[name]) for r in population], "a", "b"
        )

    return dict(
        screened=len(rows),
        triggered=len(active),
        dispositions=dict(Counter(r["decision"] for r in active)),
        original_reasons=dict(Counter(r["original_reason"] for r in active)),
        triggered_counts={
            k: ledger.totals([dict(x=r[k]) for r in active], ("x",))["x"]
            for k in POLICIES
        },
        search_minus={
            k: dict(triggered=delta(active, k), screened=delta(rows, k))
            for k in POLICIES
            if k != "search"
        },
    )


def report(data):
    source = csv.reader(StringIO(data.decode("ascii")))
    if tuple(next(source)) != HEADER:
        raise ValueError("conditional outcome columns")
    parts = {k: [] for k in BLOCKS}
    expected = (
        (name, str(seed), str(i))
        for name, (seed, n) in BLOCKS.items()
        for i in range(n)
    )
    for values, index in zip(source, expected, strict=True):
        if tuple(values[:3]) != index:
            raise ValueError("missing or out-of-order request")
        row = dict(zip(HEADER, values, strict=True))
        validate(row)
        parts[row["block"]].append(row)
    return dict(
        format="swept-rescue-ledger-1",
        scope="synthetic",
        csv_sha256=digest(data),
        conditions={k: summarize(v) for k, v in parts.items()},
        combined=summarize(parts["E"] + parts["F"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", nargs="?", type=Path, default=HERE)
    result = ledger.publish(p.parse_args().directory, derive=report)
    panel = result["combined"]
    print(panel["screened"], "screened,", panel["triggered"], "original declines")
    for name, totals in panel["triggered_counts"].items():
        print(
            name,
            totals["success"],
            "arrivals,",
            totals["strike"],
            "strikes on the declined subset",
        )
    print("Verified", result["csv_sha256"])


if __name__ == "__main__":
    main()
