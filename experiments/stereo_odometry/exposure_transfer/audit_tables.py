"""Cross-check published counts using only Python's standard library."""

from __future__ import annotations

import argparse
import csv
from itertools import product
from pathlib import Path

SECTIONS = ("12", "20")
CONDITIONS = ("original", "glare", "asymmetric", "veil")
READERS = ("raw", "uniform", "clahe", "local", "switch", "adaptive")
SPANS = ("1", "5", "10", "25")
GROUPS = ("unchanged", "corrected", "changed", "unusable")
KEY = ("section", "condition", "reader")


def table(folder, name, extra=()):
    columns = KEY + tuple(k for k, _ in extra)
    possible = set(product(SECTIONS, CONDITIONS, READERS, *(v for _, v in extra)))
    values = {}
    with (folder / name).open(encoding="ascii", newline="") as handle:
        for row in csv.DictReader(handle):
            key = tuple(row[k] for k in columns)
            if key not in possible or key in values:
                raise ValueError(f"unexpected or duplicate {key} in {name}")
            values[key] = row
    if values.keys() != possible:
        raise ValueError(f"missing entries in {name}")
    return values


def check(folder):
    transitions = table(folder, "transitions.csv")
    windows = table(folder, "windows.csv", (("span_m", SPANS),))
    sensitivity = table(folder, "sensitivity.csv")
    groups = table(folder, "treatments.csv", (("treatment", GROUPS),))
    totals = {}
    for key, trial in transitions.items():
        section, condition, reader = key
        baseline = section, condition, "raw"
        adaptive = section, condition, "adaptive"

        def require(test, quantity):
            if not test:
                raise ValueError(f"inconsistent {quantity} for {key}")

        intervals = int(trial["intervals"])
        require(
            intervals == int(transitions[section, "original", "raw"]["intervals"]) > 0,
            "clock",
        )
        fields = ("original", "uniform", "clahe", "local", "detail", "unusable")
        require(
            sum(int(trial[f]) for f in fields) == int(trial["pairs"]) == intervals + 1,
            "pairs",
        )
        require(
            0
            <= int(trial["launch_intervals"])
            <= int(trial["longest_chain"])
            <= int(trial["accepted"])
            <= intervals,
            "continuity",
        )
        partitions = [groups[(*key, g)] for g in GROUPS]
        for k in (
            "intervals",
            "accepted",
            "gained_over_raw",
            "lost_from_raw",
            "attempts",
        ):
            counts = [int(p[k]) for p in partitions]
            require(min(counts) >= 0 and sum(counts) == int(trial[k]), k)
        for g, p in zip(GROUPS, partitions, strict=True):
            source = groups[(*baseline, g)]
            require(
                0
                <= int(p["accepted"])
                <= int(p["intervals"])
                == int(source["intervals"]),
                "group size",
            )
            require(
                int(source["accepted"])
                + int(p["gained_over_raw"])
                - int(p["lost_from_raw"])
                == int(p["accepted"]),
                "recovered intervals",
            )
        for distance in SPANS:
            panel = windows[(*key, distance)]
            n = int(panel["possible"])
            candidate = windows[(*adaptive, distance)]
            require(
                n == int(windows[section, "original", "raw", distance]["possible"]) > 0,
                "denominator",
            )
            require(
                0 <= int(panel["within_100_mm"]) <= int(panel["supported"]) <= n,
                "supported windows",
            )
            require(
                0
                <= int(panel["common"])
                <= int(panel["paired_with_adaptive"])
                <= min(int(panel["supported"]), int(candidate["supported"])),
                "paired windows",
            )
            net = int(panel["newly_within_100_mm"]) - int(
                panel["no_longer_within_100_mm"]
            )
            require(
                net == int(candidate["within_100_mm"]) - int(panel["within_100_mm"]),
                "paired change",
            )
        ten = windows[(*key, "10")]
        comparison = sensitivity[key]
        for field in ("possible", "supported", "within_100_mm"):
            require(comparison[field] == ten[field], "second 10 m calculation")
        thresholds = [
            int(comparison[f"within_{limit}_mm"])
            for limit in (50, 80, 100, 125, 150, 200)
        ]
        require(
            sorted(thresholds) == thresholds
            and 0 <= thresholds[0] <= thresholds[-1] <= int(ten["supported"]),
            "threshold order",
        )
        if condition != "original":
            amounts = totals.setdefault((section, reader), [0, 0])
            amounts[0] += int(ten["within_100_mm"])
            amounts[1] += int(ten["possible"])
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=Path(__file__).parent)
    folder = p.parse_args().folder
    totals = check(folder)
    for key, row in table(folder, "sensitivity.csv").items():
        if row["stats_within_1nm"] == "0":
            print("FAILED 1 nm statistic check on", *key)
    print("Artificial conditions only · continuous 10 m windows within 100 mm")
    for section, reader in product(SECTIONS, READERS):
        accepted, n = totals[section, reader]
        print(f"{section} {reader:8s} {accepted:5d}/{n:<5d} {100 * accepted / n:5.1f}%")


if __name__ == "__main__":
    main()
