"""Paired contact recovery, event rates and actual versus predicted precision."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from active_grasp import summary
from grasp_revisit import recording
from rover_replay.records import canonical, digest

from . import trial as T

PAIRS = (
    ("first", "original"),
    ("ranked", "original"),
    ("robust", "original"),
    ("strict", "original"),
    ("ranked", "first"),
    ("robust", "first"),
    ("robust", "ranked"),
    ("strict", "robust"),
)
ADVERSE = (
    "unintended_contact",
    "lost",
    "mechanical_refusal",
    "wrong_tool",
    "other_failure",
)


def describe(data):
    if not data:
        return None
    a, b = np.quantile(data, [0.5, 0.95]).tolist()
    return dict(n=len(data), mean=float(np.mean(data)), median=a, p95=b)


def paired(rows, key, a, b, events):
    deltas = events[a].astype(float) - events[b]
    differences = {}
    incidents = []
    for i, k in enumerate(T.EVENTS):
        differences[k] = summary.estimate(deltas[:, i])
        if k in ADVERSE:
            for j in np.flatnonzero(deltas[:, i]):
                current = a if deltas[j, i] > 0 else b
                y = T.selected(rows[j], key, current) or {}
                incidents.append(
                    dict(
                        index=rows[j]["index"],
                        seed=rows[j]["scene"]["seed"],
                        event=k,
                        change="new" if current == a else "prevented",
                        reason=y.get("reason"),
                        impact=y.get("obstacle_hit"),
                    )
                )
    changed = 0
    errors = []
    for row in rows:
        commands = row["observations"][key]["commands"]
        changed += int(commands[a] != commands[b])
        x = T.selected(row, key, a) or {}
        y = T.selected(row, key, b) or {}
        if x.get("verified") and y.get("verified"):
            errors.append(x["error_mm"] - y["error_mm"])
    return dict(
        **differences,
        incidents=incidents,
        changed=changed,
        both_verified=len(errors),
        error_mm=summary.estimate(errors, percent=False) if errors else None,
    )


def group(rows, key):
    plans = [row["observations"][key]["plan"] for row in rows]
    event_data = {}
    methods = {}
    for method in T.R.METHODS:
        values = [T.events(row, key, method) for row in rows]
        matrix = np.array([[d[e] for e in T.EVENTS] for d in values], np.uint8)
        event_data[method] = matrix
        totals = dict(zip(T.EVENTS, matrix.sum(0).tolist(), strict=True))
        cuts = {}
        for reason in T.R.RECONSIDER:
            ix = [i for i, p in enumerate(plans) if p["grip"]["outcome"] == reason]
            cuts[reason] = dict(
                starts=len(ix),
                **dict(zip(T.EVENTS, matrix[ix].sum(0).tolist(), strict=True)),
            )
        err = []
        extra = []
        covered = []
        scales = []
        failures = []
        for row, p, events in zip(rows, plans, values, strict=True):
            y = T.selected(row, key, method)
            option = p["choices"][method]
            if y and y["verified"]:
                err.append(y["error_mm"])
                if option is not None:
                    estimate = p["candidates"][option]["estimate"]
                    extra.append(y["error_mm"])
                    scales.append(estimate["radius_mm"])
                    residual = np.linalg.norm(
                        np.subtract(estimate["expected_mm"], y["xy_mm"])
                    )
                    covered.append(int(residual <= estimate["radius_mm"]))
            if any(events[k] for k in ADVERSE):
                failures.append(
                    dict(
                        index=row["index"],
                        reason=(y or {}).get("reason"),
                        replacement=option,
                        obstacle_hit=(y or {}).get("obstacle_hit"),
                        events=[k for k in ADVERSE if events[k]],
                    )
                )
        methods[method] = dict(
            **totals,
            failed=failures,
            by_prior_hold=cuts,
            error_mm=describe(err),
            extra_verified=describe(extra),
            radius_mm=describe(scales),
            covered=sum(covered),
        )
    quantities = Counter()
    for p in plans:
        quantities.update(p["counts"])
    return dict(
        starts=len(rows),
        initial=dict(Counter(p["grip"]["outcome"] for p in plans)),
        origins=dict(Counter(str(p["grip"]["frames"]) for p in plans if p["withheld"])),
        with_candidate=sum(bool(p["candidates"]) for p in plans),
        multiple=sum(len(p["candidates"]) > 1 for p in plans),
        tests=dict(quantities),
        methods=methods,
        paired_pp={
            a + "_minus_" + b: paired(rows, key, a, b, event_data) for a, b in PAIRS
        },
    )


def score(rows, part):
    results = [d for row in rows for d in row["results"].values()]
    unique = {
        k: sum(v[k] for v in results)
        for k in ("mechanical", "verified", "unintended_contact", "lost")
    }
    return dict(
        unique=dict(commands=len(results), **unique),
        conditions={k: group(rows, k) for k in T.conditions(part)},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    readers = T.estimate.Readers.load()
    groups, archives = {}, {}
    seen = set()
    for part in T.SIZES:
        rows, archives[part] = T.load(a.root, part, readers, a.pilot)
        for row in rows:
            for item in row["observations"].values():
                key = item["capture"]
                if key in seen:
                    raise ValueError("repeated camera sample")
                seen.add(key)
        groups[part] = score(rows, part)
        for key, grouped in groups[part]["conditions"].items():
            print(
                part,
                key,
                {
                    k: [
                        v[e]
                        for e in (
                            "holds",
                            "verified",
                            "within_5",
                            "unintended_contact",
                            "lost",
                        )
                    ]
                    for k, v in grouped["methods"].items()
                },
                flush=True,
            )
    report = dict(
        format="alternative-contact-score-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        groups=groups,
        archives=archives,
        source=digest(Path(__file__).read_bytes()),
    )
    print(recording.save(a.output, canonical(report) + b"\n", a.verify))


if __name__ == "__main__":
    main()
