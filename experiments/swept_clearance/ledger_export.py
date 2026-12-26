"""Join the four scored experiments by road and verify the public audit table."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
from pathlib import Path

from rover_replay.records import digest, parse, seal
from . import drive, ledger


def status(summary):
    moving = not summary["original"]["settled"]
    if summary["declined"]:
        return "decline"
    if summary["impact"]["first_ms"] is not None:
        return "moving_strike" if moving else "strike"
    if summary["no_contact_success"]:
        return "arrival"
    return "moving" if moving else "miss"


def collect_alerts(reference):
    table = {}
    for arm in ledger.OPTIONS:
        for name, rule in reference["arms"][arm]["controls"].items():
            times = dict(rule["nuisance_ms"])
            times.update({r["id"]: r["first_ms"] for r in rule["incidents"]})
            table[arm, name] = times
    return table


def entries(repo, gate, warnings, stop):
    times = collect_alerts(warnings)
    active = {k: {e["id"]: e for e in group} for k, group in stop.items()}
    spec = repo.recipe
    for package, _ in repo.read():
        block, i = spec["block"], package["index"]
        label = f"{block}/{i}"
        row = dict(block=block, seed=spec["seed"], index=i)
        for name, case in package["cases"].items():
            record = case["arms"][drive.previous.METHOD]["summary"]
            row[name] = status(record)
            if name not in ledger.OPTIONS or record["declined"]:
                continue
            row[f"{name}_end_m"] = record["end_m"]
            row[f"{name}_hit_ms"] = record["impact"]["first_ms"]
            for rule in ledger.WARNINGS:
                row[f"{name}_{rule}_ms"] = times[name, rule].get(label)
            intervention = active[name].get(label)
            if intervention is not None:
                for rule, t in intervention["schedule"].items():
                    if t is not None:
                        hit = intervention["trials"][str(t)]["first_ms"]
                        row[f"{name}_stop_{rule}_hit_ms"] = -1 if hit is None else hit
        if gate is not None:
            for rule, prior in gate["earlier"].items():
                row[rule] = "selected" if label in prior else "candidate"
        yield row


def check_counts(summary, scored):
    for arm, counts in summary["counts"].items():
        if any(scored["arms"][arm][k] != v for k, v in counts.items()):
            raise ValueError("different arrival or impact count")


def check_motion(summary, warnings, stop):
    for arm, motion in summary["motion"].items():
        earlier = warnings[arm]
        for name, values in motion["warnings"].items():
            if any(earlier["controls"][name][k] != v for k, v in values.items()):
                raise ValueError("different warning ledger")
        for name, values in motion["stops"].items():
            original = stop[arm]["interventions"][name]
            if any(
                (len(original[k]) if isinstance(original[k], list) else original[k])
                != v
                for k, v in values.items()
            ):
                raise ValueError("different cut ledger")


def check_changes(summary, scored):
    for rule, contrast in summary.items():
        before = scored[rule]
        if contrast["difference"] != before["bootstrap"][
            "candidate_minus_reference"
        ] or any(
            contrast[a] != len(before[b])
            for a, b in (
                ("gains", "wins"),
                ("losses", "losses"),
                ("added", "new_strikes"),
                ("removed", "removed_strikes"),
            )
        ):
            raise ValueError("different paired score")


def build(setup, root, original, gate, warnings, stop):
    scores, arbitration, signals, cuts = map(parse, (original, gate, warnings, stop))
    if (
        scores["residuals"] != setup.key
        or scores["smoke"]
        or any(doc["score"] != digest(original) for doc in (arbitration, signals, cuts))
        or cuts["warnings"] != digest(warnings)
    ):
        raise ValueError("different experiment sources")
    target = StringIO()
    writer = csv.DictWriter(target, fieldnames=ledger.HEADER, lineterminator="\n")
    writer.writeheader()
    for block in ledger.PANEL:
        repo = drive.store(root, block, setup)
        if repo.inventory()[1] != scores["sources"][block]:
            raise ValueError("different archive for paired table")
        writer.writerows(
            entries(
                repo,
                arbitration["conditions"].get(block),
                signals["conditions"][block],
                cuts["trials"][block],
            )
        )
    data = target.getvalue().encode("ascii")
    report = ledger.report(data)
    for name, summary in report["conditions"].items():
        ref = scores["conditions"][name]
        gates = arbitration["conditions"].get(name, {"arms": {}})
        check_counts(summary, dict(arms=ref["arms"] | gates["arms"]))
        check_motion(
            summary,
            signals["conditions"][name]["arms"],
            cuts["conditions"][name]["arms"],
        )
    main, secondary = report["primary_abcd"], report["gate_cd"]
    check_counts(main, scores["primary"])
    check_counts(secondary, arbitration["primary"])
    check_changes(main["candidate_minus"], scores["primary"]["candidate_minus"])
    check_changes(secondary["learned_minus"], arbitration["primary"]["learned_minus"])
    check_motion(
        report["descriptive_acd"], signals["combined_acd"], cuts["combined_acd"]
    )
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    drive.arguments(p)
    for name in ("scores", "gate", "warnings", "stops", "directory"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    data = build(
        drive.Setup.open(args),
        args.out,
        args.scores.read_bytes(),
        args.gate.read_bytes(),
        args.warnings.read_bytes(),
        args.stops.read_bytes(),
    )
    path = args.directory / ledger.CSV
    if args.verify:
        if path.read_bytes() != data:
            raise ValueError("changed paired outcome rows")
    else:
        seal(path, data)
    ledger.publish(args.directory, verify=args.verify)
    print(digest(data))


if __name__ == "__main__":
    main()
