"""Score the paired placement and observation-only contrasts on every request."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from active_grasp.summary import estimate
from optical_release import reader as R, score as S
from release_reference import score as prior
from rover_replay.records import canonical, digest
from . import trial as T, fixture as F, visibility as V, observer as H

CONTROL = "independent"


def projection(row, name):
    return dict(
        row,
        observed=row["observed"][name],
        residual_mm=row["residual_mm"].get(name, {}),
    )


def tally(rows, key, truth):
    methods = {}
    flags = {}
    views = [r["observed"][key]["review"] for r in rows if r["observed"]]
    for method in H.METHODS:
        methods[method], flags[method] = prior.method(rows, key, method, truth)
    partial = [
        d
        for v in views
        if v["methods"]["partial"]["reason"] == "accepted"
        and v["methods"][CONTROL]["reason"] == "missing_witness"
        for d in v["occlusion"]
    ]
    hidden = [V.hidden(v["visible"]) for v in views]
    return dict(
        captures=len(views),
        missing_pair=sum(bool(z) for z in hidden),
        missing_detections=sum(map(len, hidden)),
        witness=dict(Counter(v["witness"]["reason"] for v in views)),
        missing_support=dict(Counter(d["reason"] for d in partial)),
        methods=methods,
        versus_independent_pp={
            m: prior.difference(flags[m], flags[CONTROL])
            for m in (*H.EXTRA, "raw", "fallback", "independent_margin")
        },
    ), flags


def compare(layouts, key, truth):
    methods = {}
    flags = {}
    for name, rows in layouts.items():
        methods[name], flags[name] = tally(rows, key, truth)
    effects = {
        m: prior.difference(flags["relocated"][m], flags["native"][m])
        for m in (CONTROL, *H.EXTRA)
    }
    return dict(layouts=methods, relocated_minus_native_pp=effects)


def occlusion(rows, name):
    rays = []
    counts = Counter()
    surfaces = Counter()
    solids = Counter()
    starts = []
    for row in rows:
        values = row["hidden"].get(name, [])
        if values:
            starts.append(row["index"])
        for v in values:
            counts.update(v["surfaces"])
            solids.update(v["solids"])
            for label, n in v["surfaces"].items():
                if n:
                    surfaces[label] += 1
            rays.append(v)
    return dict(
        starts=starts,
        missing_detections=len(rays),
        obstructed=sum(v["surfaces"].get("visible", 0) < v["ink"] for v in rays),
        blocked_fraction=S.stats(
            [1 - v["surfaces"].get("visible", 0) / v["ink"] for v in rays]
        ),
        ink=sum(v["ink"] for v in rays),
        surfaces=dict(counts),
        solids=dict(solids),
        intersecting_surfaces=dict(surfaces),
        inside_hand_envelope=sum(v["inside_envelope"] for v in rays),
        minimum_pivot_mm=min((v["nearest_pivot_mm"] for v in rays), default=None),
    )


def additional(rows):
    labels = ("repeat", "translated")
    selected = [r for r in rows if r["additional"]]
    requests = [r["additional"] for r in selected]
    details = {}
    for key in labels:
        detections = [q[key] for q in requests]
        errors = [d["error_mm"] for d in detections if d["error_mm"] is not None]
        details[key] = dict(
            detected=len(errors),
            readable=sum(d["readable"] for d in detections),
            error_mm=S.stats(errors),
        )
    changes = np.array(
        [
            int(v["translated"]["readable"]) - int(v["repeat"]["readable"])
            for v in requests
        ],
        int,
    )
    all_starts = np.zeros(len(rows), int)
    for r, d in zip(selected, changes, strict=True):
        all_starts[r["index"]] = d
    return dict(
        travel_mm=V.TRAVEL_MM,
        requested=len(requests),
        foreground=sum(q["request"]["observed_foreground"] > 0 for q in requests),
        views=details,
        conditional_delta_pp=estimate(changes) if requests else None,
        per_start_delta_pp=estimate(all_starts),
        recovered=[int(i) for i in np.flatnonzero(all_starts > 0)],
        regressed=[int(i) for i in np.flatnonzero(all_starts < 0)],
    )


def group(rows):
    events = [T.O.events(r, T.RAW) for r in rows]
    totals = {k: sum(v[k] for v in events) for k in T.O.EVENTS}
    truth = np.array([v["within_5"] for v in events], bool)
    reads = [r["measurements"][T.RAW] for r in rows if r["measurements"][T.RAW]]
    layouts = {name: [projection(r, name) for r in rows] for name in F.LAYOUTS}
    return dict(
        starts=len(rows),
        transfer=totals,
        post_contact=sum(bool(m["added_contact"]) for m in reads),
        stop_reasons=dict(
            Counter(
                m["reason"] or m["ledger"] or m["phase"]
                for m in reads
                if not m["verified"]
            )
        ),
        conditions={k: compare(layouts, k, truth) for k in T.F.CASES},
        occlusion={k: occlusion(rows, k) for k in F.LAYOUTS},
        additional=additional(rows),
    )


def report(folder, pilot):
    b = T.O.E.Readers.load()
    profile = T.A.Profile.issued()
    layout, receipt = T.layouts()
    groups = {}
    archives = {}
    for part in T.SIZES:
        rows, archives[part] = T.load(folder, part, b, pilot, profile, receipt)
        groups[part] = group(rows)
    return dict(
        format="witness-placement-results-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        layout=layout,
        placement=receipt,
        hand_envelope_mm=V.ENVELOPE_MM,
        groups=groups,
        archives=archives,
        score=digest(Path(__file__).read_bytes()),
        methods=digest(Path(prior.__file__).read_bytes()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.O.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = report(a.root, a.pilot)
    print(R.save(a.output, canonical(result) + b"\n", a.verify))
    for name, g in result["groups"].items():
        print(name, g["starts"], g["transfer"]["within_5"])
        if name == "negative":
            continue
        for key in ("nominal", "both", "shared", "coupled"):
            m = g["conditions"][key]["layouts"]
            print(
                key,
                [
                    (v["true"], v["false"], v["inaccurate"])
                    for layout in F.LAYOUTS
                    for v in (m[layout]["methods"][CONTROL],)
                ],
            )


if __name__ == "__main__":
    main()
