"""Count every request and compare wrist changes on matched physical starts."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from active_grasp.summary import estimate
from grasp_revisit.recording import save
from grip_recourse.score import describe, ADVERSE
from rover_replay.records import canonical, digest

from . import trial as T, reader as R

PAIRS = (
    ("guarded", "fixed"),
    ("coarse", "fixed"),
    ("limited", "fixed"),
    ("fine", "fixed"),
    ("guarded", "fine"),
    ("fine", "coarse"),
    ("fine", "limited"),
    ("moving_geometry", "fixed_geometry"),
    ("fine", "moving_geometry"),
    ("guarded_veto", "fixed_veto"),
    ("guarded_veto", "guarded"),
    ("fixed_veto", "fixed"),
)


def per_method(rows, method):
    counts = Counter()
    errors = []
    headings = []
    changes = []
    changed_accuracy = []
    prediction = []
    covered = []
    incidents = []
    motions = []
    flags = []
    for row in rows:
        f = T.events(row, method)
        flags.append(f)
        counts.update(f)
        opt = T.option(row, method)
        result = T.selected(row, method)
        if any(f[k] for k in ADVERSE):
            incidents.append(
                dict(
                    index=row["index"],
                    changed=f["changed"],
                    events=[k for k in ADVERSE if f[k]],
                    reason=(result or {}).get("reason"),
                    obstacle=(result or {}).get("obstacle_hit"),
                )
            )
        if not opt:
            continue
        if f["changed"]:
            changes.append(abs(opt["turn"] - T.family(row, method)["fixed"]["turn"]))
        if not f["verified"]:
            continue
        errors.append(result["error_mm"])
        headings.append(abs(result["heading_error_rad"]))
        motions.append(result["elapsed_ms"])
        if f["changed"]:
            changed_accuracy.append(result["error_mm"])
            point = np.asarray(opt["axes"]) @ row["evidence"]["marker_mm"]
            predicted = point + np.subtract(opt["chosen_mm"], opt["request_mm"])
            residual = float(np.linalg.norm(np.subtract(predicted, result["xy_mm"])))
            prediction.append(residual)
            if opt["radius_mm"] is not None:
                covered.append(int(residual <= opt["radius_mm"]))
    return dict(
        **counts,
        error_mm=describe(errors),
        heading_error_rad=describe(headings),
        elapsed_ms=describe(motions),
        turn_change_rad=describe(changes),
        incidents=incidents,
        changed_error_mm=describe(changed_accuracy),
        changed_covered=sum(covered) if covered else None,
        changed_prediction_error_mm=describe(prediction),
    ), flags


def contrast(rows, a, b, flags):
    def vector(method, name):
        return np.array([v[name] for v in flags[method]], float)

    effects = {k: estimate(vector(a, k) - vector(b, k)) for k in T.EVENTS}
    changes = []
    errors = []
    time = []
    turns = []
    for i, row in enumerate(rows):
        x, y = T.selected(row, a), T.selected(row, b)
        changed = (x or {}).get("transfer") != (y or {}).get("transfer")
        if changed:
            changes.append(i)
        if x and y and x["verified"] and y["verified"]:
            errors.append(x["error_mm"] - y["error_mm"])
            if changed:
                time.append(x["elapsed_ms"] - y["elapsed_ms"])
                turns.append(abs(x["turn"] - y["turn"]))
    return dict(
        **effects,
        changes=changes,
        both_verified=len(errors),
        error_mm=estimate(errors, percent=False) if errors else None,
        changed_and_verified=len(time),
        elapsed_delta_ms=estimate(time, percent=False) if time else None,
        absolute_delta_rad=describe(turns),
    )


def group(rows):
    methods = {}
    flags = {}
    for k in R.METHODS:
        methods[k], flags[k] = per_method(rows, k)
    search = {}
    for family in ("geometry", "camera"):
        count = Counter()
        angles = []
        for row in rows:
            value = row["evidence"]["families"].get(family)
            if value and value["trigger"]:
                count.update(value["counts"])
                angles.append(len(value["history"]))
        search[family] = dict(tests=dict(count), turns=describe(angles))
    values = [v for r in rows for v in r["results"].values()]
    return dict(
        starts=len(rows),
        methods=methods,
        search=search,
        prior=dict(Counter(r["evidence"]["grip"]["outcome"] for r in rows)),
        unique=dict(
            commands=len(values),
            **{
                k: sum(x[k] for x in values)
                for k in ("mechanical", "verified", "lost", "unintended_contact")
            },
        ),
        paired_pp={f"{a}_minus_{b}": contrast(rows, a, b, flags) for a, b in PAIRS},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.G.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    b = R.E.Readers.load()
    groups = {}
    archives = {}
    for part in T.SIZES:
        rows, archives[part] = T.load(a.root, part, b, a.pilot)
        value = groups[part] = group(rows)
        print(
            part,
            {
                k: [
                    v["holds"],
                    v["verified"],
                    v["within_5"],
                    v["unintended_contact"],
                    v["lost"],
                ]
                for k, v in value["methods"].items()
            },
        )
    data = dict(
        format="free-heading-results-v1",
        scope="synthetic",
        approval=False,
        orientation_free=True,
        pilot=a.pilot,
        groups=groups,
        archives=archives,
        source=digest(Path(__file__).read_bytes()),
    )
    print(save(a.output, canonical(data) + b"\n", a.verify))


if __name__ == "__main__":
    main()
