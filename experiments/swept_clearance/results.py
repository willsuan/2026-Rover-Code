"""Request-level paired statistics. Declining cannot remove a hard road."""

from __future__ import annotations

from collections import Counter

import numpy as np

from rover_dynamics.scores import paired


ENDPOINTS = ("success", "strike", "declined", "unsettled")


def summarize(entries):
    outcomes = [e["outcome"] for e in entries]
    errors = [o["end_m"] for o in outcomes if not o["declined"]]
    strikes = [e for e in entries if e["outcome"]["strike"]]
    return dict(
        requests=len(entries),
        departures=len(errors),
        **{k: sum(int(x[k]) for x in outcomes) for k in (*ENDPOINTS, "rerouted")},
        median_m=float(np.median(errors)) if errors else None,
        p95_m=float(np.percentile(errors, 95)) if errors else None,
        declines=dict(
            Counter(e["reason"] for e in entries if e["outcome"]["declined"])
        ),
        contacts=[
            dict(id=e["id"], impact=e["impact"], sweep=e["sweep"], probe=e["probe"])
            for e in strikes
        ],
    )


def compare(first, second):
    ids = [e["id"] for e in first]
    if ids != [e["id"] for e in second] or len(set(ids)) != len(ids) or len(ids) < 2:
        raise ValueError("unmatched or repeated request")

    def arrays(values):
        return {
            key: np.array([row["outcome"][key] for row in values], dtype=bool)
            for key in ENDPOINTS
        }

    a, b = arrays(first), arrays(second)

    def names(mask):
        return [ids[i] for i in np.flatnonzero(mask)]

    return dict(
        bootstrap=paired(a, b, samples=4000, seed=2731),
        wins=names(a["success"] & ~b["success"]),
        losses=names(b["success"] & ~a["success"]),
        new_strikes=names(a["strike"] & ~b["strike"]),
        removed_strikes=names(b["strike"] & ~a["strike"]),
        new_declines=names(a["declined"] & ~b["declined"]),
        recovered=names(a["success"] & b["declined"]),
        forfeited=names(b["success"] & a["declined"]),
    )


def table(records):
    data = {k: summarize(rows) for k, rows in records.items()}
    changes = {
        k: compare(records["candidate"], rows)
        for k, rows in records.items()
        if k != "candidate"
    }
    return dict(arms=data, candidate_minus=changes)


def recommend(primary):
    arms = primary["arms"]
    delta = primary["candidate_minus"]["selected"]["bootstrap"]
    low, _ = delta["candidate_minus_reference"]["success"]["interval95"]
    return (
        low > 0.0
        and arms["candidate"]["strike"] < arms["selected"]["strike"]
        and arms["candidate"]["success"] >= arms["prior"]["success"]
        and arms["candidate"]["strike"] <= arms["prior"]["strike"]
    )
