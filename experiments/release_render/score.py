"""Separate a change in synthetic image formation from a change in calibration."""

from __future__ import annotations
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
from active_grasp.summary import estimate
from optical_release import reader as R, score as S, demo as E
from release_mixture import reader as M, demo as D
from rover_replay.records import canonical, digest

from . import trial as T, fit

BASE = "bulk"
FIXED = "scalar_original_limits"
REFIT = "scalar_refitted"


def decide(row, key, limits, distribution):
    sensor = row["measurements"][key] or {}
    plan = row["plan"]
    point = plan["marker_mm"]
    jaw = sensor.get("jaw")
    view = sensor.get("view")
    if key == T.T.BLIND:
        answer = T.T.freeze(point, plan["selection"], jaw, view, limits, distribution)
        if "review" in row and row["review"] != answer:
            raise ValueError("mixed-force verdict changed before rerendering")
        return answer
    return dict(states=S.decisions(point, plan["selection"], jaw, view, limits))


def stats(rows, key, limits, distribution):
    flags = [T.O.events(v, key) for v in rows]
    transfer = {k: sum(x[k] for x in flags) for k in T.O.EVENTS}
    truth = np.array([v["within_5"] for v in flags], bool)
    answers = [decide(v, key, limits, distribution) for v in rows]
    counts = {}
    trails = {}
    for name in answers[0]["states"]:
        states = [a["states"][name] for a in answers]
        counts[name], trails[name] = S.tabulate(states, truth)
        counts[name]["cost_5"] = 5 * counts[name]["false"] + counts[name]["missed"]
        counts[name]["false_indices"] = [
            r["index"] for r, ok in zip(rows, trails[name]["false"], strict=True) if ok
        ]
    values = [v["measurements"][key] for v in rows]
    available = [
        v for v in values if v and v["view"] and v["view"]["status"] == "available"
    ]
    errors = [S.C.error(v, "paired") for v in available]
    radius = [S.C.radius(v["view"], limits) for v in available]
    return dict(
        starts=len(rows),
        transfer=transfer,
        methods=counts,
        available=len(available),
        errors_mm=S.stats(errors),
        radius_mm=S.stats(radius),
        scaled_coverage=sum(e <= r for e, r in zip(errors, radius, strict=True)),
        status=dict(Counter(v["view"]["status"] for v in values if v and v["view"])),
    ), trails


def paired(a, b):
    return {
        k: {
            m: estimate(a[k][m].astype(int) - b[k][m].astype(int))
            for m in ("true", "false", "confirmed")
        }
        for k in ("jaw_interval", "jaw_optical", "shaft_5", "table_5")
        if k in a
    }


def comparison(rows, key, b, limits, distribution):
    old = [v["original"] for v in rows]
    new = [T.recover(v) for v in rows]
    raw, previous = stats(old, key, b.limits, b.empirical)
    same, held = stats(new, key, b.limits, b.empirical)
    refit, updated = stats(new, key, limits, distribution)
    changed = [v["scalar"][key] for v in rows if v["scalar"][key]]
    dx = []
    e = []
    for a, z in zip(old, new, strict=True):
        first = a["measurements"][key]
        last = z["measurements"][key]
        if first and first["view"]:
            x = first["view"]["estimates"]["paired"]
            y = last["view"]["estimates"]["paired"]
            if x and y:
                dx.append(float(np.linalg.norm(np.subtract(x["xy_mm"], y["xy_mm"]))))
                e.append(S.C.error(last, "paired") - S.C.error(first, "paired"))
    return dict(
        samples=len(rows),
        depth={k: sum(v[k] for v in changed) for k in ("pixels", "changed", "over_mm")},
        windows_changed=sum(v["changed"] > 0 for v in changed),
        paired_displacement_mm=S.stats(dx),
        paired_error_delta_mm=estimate(e, percent=False) if e else None,
        methods={BASE: raw, FIXED: same, REFIT: refit},
        fixed_minus_bulk_pp=paired(held, previous),
        refit_minus_bulk_pp=paired(updated, previous),
        refit_minus_fixed_pp=paired(updated, held),
    )


def note(row, key, limits, distribution):
    read = row["measurements"][key]
    view = read["view"] if read else None
    answer = decide(row, key, limits, distribution)
    point = row["plan"]["marker_mm"]
    pose = view["estimates"]["paired"] if view else None
    return dict(
        distance_mm=S.D.distance(pose, point) if pose else None,
        radius_mm=S.C.radius(view, limits),
        position_score=answer.get("position_score"),
        states=answer["states"],
    )


def examples(group, rows, b, limits, distribution):
    paired = [r["original"] for r in rows]
    labels = {}
    if group == "optical_matched":
        labels = {r["index"]: k for k, r in E.options(paired, b.limits)}
    elif group == "mixture_matched":
        labels = {r["index"]: k for k, r in D.options(paired)}
        if len(paired) > 25:
            labels[25] = "contact"
    elif group == "mixture_appearance" and len(paired) > 67:
        labels[67] = "boundary_false"
    results = []
    for i, label in sorted(labels.items()):
        a = paired[i]
        z = T.recover(rows[i])
        pair = {}
        for key, read in a["measurements"].items():
            if not read:
                continue
            pair[key] = dict(
                truth=read["truth"],
                bulk=note(a, key, b.limits, b.empirical),
                scalar_original_limits=note(z, key, b.limits, b.empirical),
                scalar_refitted=note(z, key, limits, distribution),
            )
        results.append(dict(index=i, label=label, cases=pair))
    return results


def report(folder, pilot):
    b = T.Inputs.load()
    fitted = fit.compute(folder, b, pilot)
    raw = (folder / "scalar.json").read_bytes()
    if raw != canonical(fitted) + b"\n":
        raise ValueError("different calibration measurements")
    limits, distribution = fit.model(fitted)
    groups = {}
    for group in T.ORIGINALS:
        if group == "calibration":
            continue
        rows, archive = T.load(folder, group, pilot, b)
        conditions = {}
        for k in (T.T.BLIND,) if T.mixed(group) else T.O.ALL:
            selected = [r for r in rows if k in r["scalar"]]
            if selected:
                conditions[k] = comparison(selected, k, b, limits, distribution)
        groups[group] = dict(
            archive=archive,
            conditions=conditions,
            examples=examples(group, rows, b, limits, distribution),
        )
    return dict(
        format="receiving-ray-sensitivity-results-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        prior=R.PROFILE,
        residuals=M.RESIDUALS,
        refit=digest(raw),
        limits=limits,
        groups=groups,
        score=digest(Path(__file__).read_bytes()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.O.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    data = report(a.root, a.pilot)
    print(R.save(a.output, canonical(data) + b"\n", a.verify))
    for group, section in data["groups"].items():
        for k, v in section["conditions"].items():
            numbers = [
                (
                    m["methods"]["jaw_interval"]["true"],
                    m["methods"]["jaw_interval"]["false"],
                )
                for m in v["methods"].values()
            ]
            print(group, k, v["samples"], numbers)


if __name__ == "__main__":
    main()
