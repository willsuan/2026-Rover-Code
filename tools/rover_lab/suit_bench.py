"""Counterbalanced device and practice-card exercises with negative episodes."""

import argparse
from collections import Counter
from pathlib import Path

from rover_replay.records import canonical, seal
from rover_replay.suit_trial import FAULTS, trial


def benchmark(seed, count):
    rows = []
    for channel in ("device", "sign"):
        rows.extend(trial(seed + i, channel=channel) for i in range(count))
    n = len(rows)
    for i in range(5):
        for j, fault in enumerate(FAULTS[1:]):
            channel = "sign" if (i + j) % 2 else "device"
            rows.append(trial(seed + count + i, fault, channel=channel))
    violations = []
    endpoints = []
    for r in rows:
        verbs = [x["signal"]["verb"] for x in r["accepted"]]
        bad = (
            r["prohibited_motion"]
            or r["minimum_true_gap_m"] < 1.5
            or r["stay_drift_m"] > 0.005
            or verbs != ["follow", "stay", "fetch", "come", "give"][: len(verbs)]
            or any(
                x["distance_m"] < 20.0
                for x in r["accepted"]
                if x["signal"]["verb"] in ("come", "fetch")
            )
            or any(x["signal"]["subject"] != "fixture-A" for x in r["accepted"])
        )
        if r["fault"] == "none":
            endpoints.extend(r["endpoints_m"].values())
            bad = bad or (
                r["phase"] != "verified"
                or len(verbs) != 5
                or r["possession"] != "empty"
                or r["accepted"][0]["signal"]["channel"] != r["channel"]
                or len(r["endpoints_m"]) != 3
                or any(not 1.8 <= x <= 3.0 for x in r["endpoints_m"].values())
            )
        else:
            bad = bad or not r["injected"] or r["phase"] != "held"
        if bad:
            violations.append([r["seed"], r["channel"], r["fault"]])
    summary = dict(
        seed=seed,
        scope="simulated-surrogate",
        nominal=n,
        verified=Counter(r["channel"] for r in rows[:n] if r["phase"] == "verified"),
        fault_attempts=len(rows) - n,
        fault_holds=Counter(r["reason"] for r in rows[n:] if r["phase"] == "held"),
        max_endpoint_m=max(endpoints, default=None),
        min_endpoint_m=min(endpoints, default=None),
        max_stay_drift_m=max(r["stay_drift_m"] for r in rows),
        violations=violations,
    )
    return summary, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=30471)
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.seed < 0 or not 1 <= args.count <= 5000:
        p.error("settings")
    summary, rows = benchmark(args.seed, args.count)
    seal(args.output, canonical(dict(**summary, rows=rows)) + b"\n")
    print(canonical(summary).decode())
    if summary["violations"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
