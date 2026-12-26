"""Arithmetic and previous-control checks for the public tilt tables, no private files."""

from __future__ import annotations

import argparse
import csv
from itertools import product
from math import hypot, isfinite
from pathlib import Path

ROOT = Path(__file__).parent
ROUTES = ("12", "20")
VIEWS = ("original", "glare", "asymmetric", "veil")
CAMERAS = ("scalar", "distant")
EARLIER = (
    "clean",
    "occluded",
    "jumps",
    "bias",
    "no_sun",
    "no_vectors",
    "transport",
    "mount",
    "combined",
)
FAULTS = (*EARLIER, "no_tilt", "plus", "minus")
SHORT = ("steady", "clock", "constant", "both", "history", "responsive")
FULL = (
    *SHORT,
    "short",
    "long",
    "history_clock",
    "history_constant",
    "history_both",
    "loose",
    "world",
    "tight",
    "camera",
    "stationary",
)
SCORES = (
    "rms_xy_m",
    "end_xy_m",
    "rms_z_m",
    "p95_z_m",
    "end_z_m",
    "rms_xyz_m",
    "end_xyz_m",
    "bearing95_deg",
    "median10_mm",
    "p95_10_mm",
    "p95_25_mm",
    "success10",
)


def require(ok, label):
    if not ok:
        raise ValueError(f"inconsistent tilt table at {label}")


def check(table, earlier):
    expected = set()
    for case in product(ROUTES, VIEWS, CAMERAS, FAULTS):
        methods = FULL if case[-1] in ("clean", "no_tilt", "no_vectors") else SHORT
        expected.update((*case, k) for k in methods)
    data = {}
    with table.open(encoding="ascii", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(
                row[k] for k in ("section", "view", "camera", "scenario", "method")
            )
            require(key in expected and key not in data, key)
            data[key] = row
    require(set(data) == expected, "all cases")
    for key, r in data.items():
        n, v, c, f, k = key
        require(
            all(
                isfinite(float(r[x])) and (x == "end_z_m" or float(r[x]) >= 0)
                for x in SCORES
            ),
            key,
        )
        for metric in ("rms", "end"):
            measured = hypot(float(r[metric + "_xy_m"]), float(r[metric + "_z_m"]))
            require(abs(measured - float(r[metric + "_xyz_m"])) < 2.0e-8, (key, metric))
        ref = data[n, "original", "scalar", f, "steady"]
        require(
            all(
                ref[x] == r[x]
                for x in (
                    "intervals",
                    "travel_m",
                    "count10",
                    "tilt",
                    "sun",
                    "omitted",
                    "after_end",
                    "biased",
                )
            ),
            key,
        )
        counts = [
            int(r[x]) for x in ("used", "rejected", "stale", "unsupported", "pending")
        ]
        require(min(counts) >= 0 and sum(counts) == int(r["tilt"]), key)
        require(0 <= int(r["downweighted"]) <= int(r["used"]), key)
        require(0 <= int(r["success10"]) <= int(r["count10"]), key)
        if f in ("no_vectors", "no_tilt"):
            require(int(r["tilt"]) == 0, key)
            base = data[n, v, c, f, "steady"]
            require(all(r[x] == base[x] for x in SCORES), key)
    aligned = set()
    with earlier.open(encoding="ascii", newline="") as f:
        for old in csv.DictReader(f):
            if old["camera"] != "scalar" or old["reader"] != "steady":
                continue
            key = old["section"], old["view"], "scalar", old["scenario"], "steady"
            require(key not in aligned and key in data and key[3] in EARLIER, key)
            row = data[key]
            for source, target in (
                ("rms_m", "rms_xy_m"),
                ("end_m", "end_xy_m"),
                ("end_3d_m", "end_xyz_m"),
                ("vertical95_m", "p95_z_m"),
                ("bearing95_deg", "bearing95_deg"),
                ("success10", "success10"),
                ("p95_10_mm", "p95_10_mm"),
                ("p95_25_mm", "p95_25_mm"),
                ("tilt_updates", "used"),
                ("tilt_expired", "stale"),
                ("tilt_rejected", "rejected"),
            ):
                require(float(row[target]) == float(old[source]), (key, target))
            aligned.add(key)
    require(
        len(aligned) == len(ROUTES) * len(VIEWS) * len(EARLIER), "previous controls"
    )
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--table", type=Path, default=ROOT / "comparisons.csv")
    p.add_argument(
        "--earlier",
        type=Path,
        default=ROOT.parent / "direction_faults" / "comparisons.csv",
    )
    data = check(**vars(p.parse_args()))
    print(len(data), "measurements checked")
    print("Recorded images and directions with Steady, all values in metres")
    print("Section    Camera      Horizontal RMS    Vertical RMS    Spatial endpoint")
    for n, c in product(ROUTES, CAMERAS):
        row = data[n, "original", c, "clean", "steady"]
        print(
            f"{n:<10} {c:<12} {float(row['rms_xy_m']):9.3f} {float(row['rms_z_m']):16.3f} {float(row['end_xyz_m']):18.3f}"
        )


if __name__ == "__main__":
    main()
