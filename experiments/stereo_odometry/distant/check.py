"""Check public counts, shape selection, thresholds and grouped RMS without raw data."""

import argparse
import csv
from itertools import product
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean

DEV = ("22", "8", "21")
EVAL = ("12", "20")
VIEWS = ("original", "glare", "asymmetric", "veil")
METHODS = (
    "stock",
    *(
        name + gain
        for name in ("rotation", "signed", "epipolar", "joint")
        for gain in ("_half", "")
    ),
)


def require(ok, key):
    if not ok:
        raise ValueError(f"failed {key}")


def read(folder):
    reference = set()
    for n in DEV:
        reference.update(
            product(
                ("dev",),
                (n,),
                VIEWS if n == "22" else ("original",),
                METHODS,
                ("factory",),
            )
        )
    reference.update(
        product(("eval",), EVAL, VIEWS, ("stock", "joint"), ("factory", "scaled"))
    )
    result = {}
    with (folder / "comparisons.csv").open(newline="", encoding="ascii") as f:
        for row in csv.DictReader(f):
            key = tuple(row[x] for x in ("split", "section", "view", "model", "scale"))
            require(key in reference and key not in result, key)
            result[key] = row
    require(set(result) == reference, "complete table")
    for key, row in result.items():
        split, n, v, k, scale = key
        base = result[split, n, v, "stock", "factory"]
        require(
            all(
                row[x] == base[x]
                for x in (
                    "intervals",
                    "accepted",
                    "prefix",
                    "complete",
                    "travel_m",
                    "possible10",
                    "supported10",
                    "bearing_windows",
                )
            ),
            key,
        )
        require(
            0
            <= int(row["success10"])
            <= int(row["supported10"])
            <= int(row["possible10"]),
            key,
        )
        reasons = [
            int(row[x])
            for x in (
                "weak",
                "inconsistent",
                "weak_information",
                "departure",
                "singular",
            )
        ]
        require(0 <= min(reasons) and sum(reasons) == int(row["refused"]), key)
        active = int(row["applied"])
        require(
            0 <= int(row["limited"]) <= active
            and active + sum(reasons) == int(row["opportunities"]),
            key,
        )
        require(bool(row["update95_deg"]) == (active > 0), key)
        require(
            all(
                isfinite(float(x)) and float(x) >= 0
                for field, x in row.items()
                if field not in ("split", "view", "model", "scale", "complete") and x
            ),
            key,
        )
        if k != "stock":
            require(
                row["opportunities"]
                == result[split, n, v, "joint", "factory"]["opportunities"],
                key,
            )
        if split == "eval":
            require(
                row["complete"] == "True"
                and row["prefix"] == row["intervals"] == row["accepted"]
                and int(row["bearing_windows"]) > 0
                and int(row["step_over1m"]) == 0,
                key,
            )
            raw = result[split, n, v, k, "factory"]
            require(
                all(
                    row[x] == raw[x]
                    for x in (
                        "shape_loss",
                        "bearing95_deg",
                        "applied",
                        "refused",
                        "update95_deg",
                    )
                ),
                key,
            )
    return result


def selection(rows):
    costs = {}
    wins = {}
    for model in METHODS:
        scores = [
            mean(
                float(rows["dev", n, v, model, "factory"]["shape_loss"])
                for v in VIEWS
                if n == "22" or v == "original"
            )
            for n in DEV
        ]
        costs[model] = mean(scores)
        wins[model] = scores
    best = min(METHODS[1:], key=costs.get)
    require(
        best == "joint"
        and costs[best] <= 0.95 * costs["stock"]
        and sum(a < b for a, b in zip(wins[best], wins["stock"])) >= 2,
        "shape selection",
    )
    return costs


def comparison(rows, n):
    pairs = [
        tuple(rows["eval", n, v, k, "factory"] for k in ("stock", "joint"))
        for v in VIEWS
    ]
    summary = {}
    for field in ("rms_xy_m", "end_xy_m", "bearing95_deg"):
        values = [[float(p[i][field]) for p in pairs] for i in (0, 1)]
        old, new = values
        require(all(b <= 1.05 * a for a, b in zip(old, new)), (n, field, "guard"))
        if field != "end_xy_m":
            require(
                new[0] <= 0.85 * old[0] and mean(new[1:]) <= 0.85 * mean(old[1:]),
                (n, field, "gain"),
            )
        summary[field] = [mean(x[1:]) for x in values]
    for stock, joint in pairs:
        for term, limit in (
            ("median10_mm", 2.0),
            ("p95_10_mm", 2.0),
            ("p95_25_mm", 10.0),
        ):
            require(
                float(joint[term]) <= float(stock[term]) + limit,
                (n, stock["view"], term),
            )
        require(
            100 * (int(stock["success10"]) - int(joint["success10"]))
            <= 2 * int(stock["possible10"]),
            (n, "coverage"),
        )
    return summary


def profile(rows, folder):
    groups = {(n, v): [] for n, v in product(EVAL, VIEWS)}
    with (folder / "profile.csv").open(newline="", encoding="ascii") as f:
        for row in csv.DictReader(f):
            groups[row["section"], row["view"]].append(row)
    for (n, v), blocks in groups.items():
        key = n, v
        previous = 0.0
        for row in blocks:
            length = float(row["end_travel_m"]) - previous
            require(
                float(row["start_travel_m"]) == previous
                and 25 <= length <= 50
                and int(row["observations"]) >= 20,
                key,
            )
            previous = float(row["end_travel_m"])
            require(0 <= int(row["applied"]) <= int(row["opportunities"]), key)
        final = rows["eval", n, v, "joint", "factory"]
        count = sum(int(x["observations"]) for x in blocks)
        require(
            count == 1 + int(final["intervals"])
            and previous == float(final["travel_m"]),
            key,
        )
        for term in ("opportunities", "applied"):
            require(sum(int(x[term]) for x in blocks) == int(final[term]), key)
        for method in ("stock", "joint"):
            rms = sqrt(
                sum(
                    int(x["observations"]) * float(x[f"{method}_rms_xy_m"]) ** 2
                    for x in blocks
                )
                / count
            )
            ref = rows["eval", n, v, method, "factory"]
            require(abs(rms - float(ref["rms_xy_m"])) <= 1.1e-6, (key, method, "RMS"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=Path(__file__).parent)
    folder = p.parse_args().folder
    rows = read(folder)
    costs = selection(rows)
    print(f"Development shape loss     {costs['stock']:.5f} -> {costs['joint']:.5f}")
    profile(rows, folder)
    print("Arithmetic means over the three artificial views at factory calibration")
    for n in EVAL:
        for field, (a, b) in comparison(rows, n).items():
            print(
                f"{n}  {field:18}   {a:7.3f} -> {b:7.3f}   {100 * (1 - b / a):5.1f}% lower"
            )


if __name__ == "__main__":
    main()
