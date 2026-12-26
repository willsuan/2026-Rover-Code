"""Audit the published paired CSV with NumPy and the repository score helper."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
from pathlib import Path

import numpy as np
from rover_replay.records import canonical, digest, seal
from rover_dynamics.scores import paired


HERE = Path(__file__).with_name("evidence")
CSV = "paired_outcomes.csv"
JSON = "paired_outcomes.json"
CHECKS = "SHA256SUMS"

# Independent copy of the predeclared panel for readers without a simulator.
PANEL = dict(
    A=(983077, 256),
    B=(983117, 256),
    C=(983147, 256),
    D=(983191, 256),
    changed=(983209, 128),
    test=(983251, 128),
    bands=(983263, 64),
    soft=(983273, 64),
)
OPTIONS = ("selected", "candidate")
MAIN = ("prior", *OPTIONS)
EXTRA = ("agreement", "static", "tips")
GATES = ("fallback", "effort", "learned", "any_departure")
WARNINGS = ("twist", "uncorrected", "current", "plan", "lateral", "confirmed")
STOPS = ("delay_0", "delay_100", "delay_200", "delay_400", "confirmed")
STATUS = ("arrival", "decline", "miss", "strike", "moving", "moving_strike")
DETAIL = (
    "end_m",
    "hit_ms",
    *(f"{w}_ms" for w in WARNINGS),
    *(f"stop_{k}_hit_ms" for k in STOPS),
)
HEADER = (
    "block",
    "seed",
    "index",
    *MAIN,
    *EXTRA,
    *GATES,
    *(f"{arm}_{k}" for arm in OPTIONS for k in DETAIL),
)


def has_gate(block):
    return block not in ("A", "B")


def stamp(text, period=2, last=8200):
    if not text:
        return None
    t = int(text)
    if str(t) != text or not 0 <= t <= last or t % period:
        raise ValueError("invalid event time")
    return t


def check_row(row):
    for arm in MAIN + EXTRA:
        valid = arm in MAIN or row["block"] == "A"
        if not (row[arm] in STATUS if valid else row[arm] == ""):
            raise ValueError("unexpected or missing policy outcome")
    for gate in GATES:
        if not (row[gate] in OPTIONS if has_gate(row["block"]) else row[gate] == ""):
            raise ValueError("unexpected or missing gate decision")
    for arm in OPTIONS:
        detail = {k: row[f"{arm}_{k}"] for k in DETAIL}
        if row[arm] == "decline":
            if any(detail.values()):
                raise ValueError("motion after decline")
            continue
        if not 0 <= float(detail["end_m"]) < 100:
            raise ValueError("invalid terminal distance")
        hit = stamp(detail["hit_ms"])
        if (hit is not None) != row[arm].endswith("strike"):
            raise ValueError("strike label disagrees with force time")
        signals = {k: stamp(detail[f"{k}_ms"], 200, 7000) for k in WARNINGS}
        if signals["confirmed"] is not None and (
            signals["twist"] is None or signals["confirmed"] < signals["twist"] + 200
        ):
            raise ValueError("confirmation without earlier signal")
        for k in STOPS:
            text = detail[f"stop_{k}_hit_ms"]
            first = signals["confirmed" if k == "confirmed" else "twist"]
            if (first is None) != (text == ""):
                raise ValueError("missing or extraneous stop replay")
            if first is not None:
                cut = first + (0 if k == "confirmed" else int(k.split("_")[1]))
                changed = None if text == "-1" else stamp(text)
                if (
                    any(t is not None and t < cut for t in (hit, changed))
                    and hit != changed
                ):
                    raise ValueError("changed force inside shared prefix")


def read(data, panel=PANEL):
    source = csv.reader(StringIO(data.decode("ascii")))
    if tuple(next(source)) != HEADER:
        raise ValueError("CSV columns")
    by_block = {k: [] for k in panel}
    expected = (
        (name, str(seed), str(i)) for name, (seed, n) in panel.items() for i in range(n)
    )
    for values, identity in zip(source, expected, strict=True):
        if tuple(values[:3]) != identity:
            raise ValueError("changed, reordered or duplicate request")
        row = dict(zip(HEADER, values, strict=True))
        check_row(row)
        by_block[row["block"]].append(row)
    return by_block


def masks(rows, arm):
    status = [r[r[arm]] if arm in GATES else r[arm] for r in rows]
    return dict(
        success=np.array([s == "arrival" for s in status]),
        strike=np.array([s.endswith("strike") for s in status]),
        declined=np.array([s == "decline" for s in status]),
        unsettled=np.array([s.startswith("moving") for s in status]),
    )


def totals(rows, arms):
    return {k: {t: int(v.sum()) for t, v in masks(rows, k).items()} for k in arms}


def comparison(rows, arm, reference):
    a, b = masks(rows, arm), masks(rows, reference)
    result = paired(a, b, samples=4000, seed=2731)
    return dict(
        gains=int((a["success"] & ~b["success"]).sum()),
        losses=int((b["success"] & ~a["success"]).sum()),
        added=int((a["strike"] & ~b["strike"]).sum()),
        removed=int((b["strike"] & ~a["strike"]).sum()),
        difference=result["candidate_minus_reference"],
    )


def followup(rows, arm):
    active = [r for r in rows if r[arm] != "decline"]
    hits = [r for r in active if r[f"{arm}_hit_ms"]]
    other = [r for r in active if not r[f"{arm}_hit_ms"]]
    controls = {}
    for w in WARNINGS:
        key = f"{arm}_{w}_ms"
        leads = [int(r[f"{arm}_hit_ms"]) - int(r[key]) for r in hits if r[key]]
        nuisance = [r for r in other if r[key]]
        controls[w] = dict(
            timely=sum(200 <= t <= 600 for t in leads),
            early=sum(t > 600 for t in leads),
            late=sum(0 < t < 200 for t in leads),
            miss=len(hits) - sum(t > 0 for t in leads),
            nuisance=len(nuisance),
            nuisance_on_success=sum(r[arm] == "arrival" for r in nuisance),
        )
    stops = {}
    for k in STOPS:
        key = f"{arm}_stop_{k}_hit_ms"
        altered = [r for r in active if r[key]]
        removed = sum(r[key] == "-1" for r in hits)
        added = sum(r[key] not in ("", "-1") for r in other)
        lost = sum(r[arm] == "arrival" for r in altered)
        stops[k] = dict(
            cuts=len(altered),
            lost=lost,
            removed=removed,
            added=added,
            strike=len(hits) - removed + added,
            success=sum(r[arm] == "arrival" for r in rows) - lost,
        )
    return dict(
        departures=len(active),
        unstruck=len(other),
        strike=len(hits),
        warnings=controls,
        stops=stops,
    )


def report(data):
    parts = read(data)
    primary = [r for name in ("A", "B", "C", "D") for r in parts[name]]
    gate = parts["C"] + parts["D"]
    acd = parts["A"] + gate
    conditions = {}
    for name, rows in parts.items():
        arms = MAIN + (EXTRA if name == "A" else ()) + (GATES if has_gate(name) else ())
        conditions[name] = dict(
            requests=len(rows),
            counts=totals(rows, arms),
            motion={k: followup(rows, k) for k in OPTIONS},
        )
    return dict(
        format="swept-ledger-1",
        scope="synthetic",
        csv_sha256=digest(data),
        bootstrap=dict(seed=2731, samples=4000, unit="request", difference="fraction"),
        conditions=conditions,
        primary_abcd=dict(
            requests=len(primary),
            counts=totals(primary, MAIN),
            candidate_minus={
                k: comparison(primary, "candidate", k) for k in ("prior", "selected")
            },
        ),
        gate_cd=dict(
            requests=len(gate),
            counts=totals(gate, OPTIONS + GATES),
            learned_minus={
                k: comparison(gate, "learned", k)
                for k in OPTIONS + GATES
                if k != "learned"
            },
        ),
        descriptive_acd=dict(
            requests=len(acd), motion={k: followup(acd, k) for k in OPTIONS}
        ),
    )


def publish(folder, *, verify=True, derive=report):
    data = (folder / CSV).read_bytes()
    summary = derive(data)
    raw = canonical(summary) + b"\n"
    checks = f"{digest(data)}  {CSV}\n{digest(raw)}  {JSON}\n".encode("ascii")
    for filename, contents in ((JSON, raw), (CHECKS, checks)):
        if verify:
            if (folder / filename).read_bytes() != contents:
                raise ValueError("different paired summary or checksum")
        else:
            seal(folder / filename, contents)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", nargs="?", type=Path, default=HERE)
    args = p.parse_args()
    data = publish(args.directory)
    for k in ("primary_abcd", "gate_cd"):
        pooled = data[k]
        print(k, pooled["requests"], "requests")
        for name, row in pooled["counts"].items():
            print(
                f"  {name:14s} {row['success']:4d} arrivals  {row['strike']:3d} strikes  {row['declined']:4d} declines"
            )
    print("Verified", data["csv_sha256"])


if __name__ == "__main__":
    main()
