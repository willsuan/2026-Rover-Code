"""Account for static evidence, its absence, and the cost of treating landmarks as fixed."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from active_grasp.summary import estimate
from optical_release import trial as O, score as reporting
from optical_release.reader import save
from rover_replay.records import canonical, digest
from . import evidence as E, rank as R, trial as T

MEASURES = (
    "true",
    "false",
    "missed",
    "accepted",
    "inaccurate",
    "false_hold",
    "covered",
    "excluded",
)


def disk(row, key, answer):
    """Evaluate an issued optical disk only after the decision is sealed."""
    if answer["reason"] != "accepted" or answer["radius_mm"] is None:
        return None
    truth = row["measurements"][T.S.RAW]["truth"]
    frame = row["observed"][key]["reference"]["original"]["frames"][answer["frame"]]
    if truth is None or not truth["settled"] or frame["pose"] is None:
        return None
    error = float(np.linalg.norm(np.subtract(frame["pose"]["xy_mm"], truth["xy_mm"])))
    return error, answer["radius_mm"]


def outcomes(rows, key, method, truth):
    answers = [T.verdict(r, key, method) for r in rows]
    result, flags = reporting.tabulate([a["state"] for a in answers], truth)
    accepted = np.array([a["reason"] == "accepted" for a in answers], bool)
    wrong = np.array(
        [
            bool(ok and row["residual_mm"][key] > 1)
            for ok, row in zip(accepted, rows, strict=True)
        ],
        bool,
    )
    disks = [disk(r, key, a) for r, a in zip(rows, answers, strict=True)]
    covered = np.array([v is not None and v[0] <= v[1] for v in disks], bool)
    excluded = np.array([v is not None and v[0] > v[1] for v in disks], bool)
    flags.update(
        accepted=accepted, inaccurate=wrong, covered=covered, excluded=excluded
    )
    result.update(
        reasons=dict(Counter(a["reason"] for a in answers)),
        accepted=int(accepted.sum()),
        covered=int(covered.sum()),
        excluded=int(excluded.sum()),
        unscored_accepted=int((accepted & ~covered & ~excluded).sum()),
        localization_mm=reporting.stats([v[0] for v in disks if v is not None]),
        radius_mm=reporting.stats([v[1] for v in disks if v is not None]),
        inaccurate=int(wrong.sum()),
        inaccurate_confirmed=int((wrong & flags["confirmed"]).sum()),
        false_indices=[rows[i]["index"] for i in np.flatnonzero(flags["false"])],
    )
    return result, flags


def account(records, key, *, effects):
    truth = np.array([O.events(r, T.S.RAW)["within_5"] for r in records], bool)
    reads = [r["observed"][key] for r in records if r["observed"]]
    gates = {
        k: dict(Counter(r["gates"][k]["reason"] for r in reads))
        for k in (*R.BASELINES, "crop_geometry", "crop_learned")
    }
    active = sum(
        r["evidence"] is not None and r["evidence"]["correction_mm"] > E.IGNORE_MM
        for r in reads
    )
    counts = {}
    flags = {}
    contrasts = {}
    for key_method in R.METHODS:
        counts[key_method], f = outcomes(records, key, key_method, truth)
        flags[key_method] = f
        if key_method == "independent":
            continue
        base = flags["history"]
        if (f["accepted"] & ~base["accepted"]).any() or (
            f["confirmed"] & ~base["confirmed"]
        ).any():
            raise ValueError("a veto promoted a withheld observation")
        withdrawn = base["accepted"] & ~f["accepted"]
        f["false_hold"] = withdrawn & ~base["inaccurate"]
        counts[key_method].update(
            added_holds=int(withdrawn.sum()),
            false_holds=int(f["false_hold"].sum()),
            lost_true=int((base["true"] & ~f["true"]).sum()),
            removed_false=int((base["false"] & ~f["false"]).sum()),
            false_hold_indices=[
                records[i]["index"] for i in np.flatnonzero(f["false_hold"])
            ],
        )
        if effects and key_method != "history":
            contrasts[key_method] = {
                metric: estimate(f[metric].astype(int) - base[metric].astype(int))
                for metric in MEASURES
            }
    paired = {}
    if effects:
        for prefix in ("", "strict_"):
            paired[prefix + "learned"] = {
                k: estimate(
                    flags[prefix + "learned"][k].astype(int)
                    - flags[prefix + "geometry"][k].astype(int)
                )
                for k in MEASURES
            }
    cropped = {}
    if effects:
        for name in R.BASELINES:
            cropped[name] = {
                k: estimate(
                    flags[name][k].astype(int) - flags["crop_" + name][k].astype(int)
                )
                for k in MEASURES
            }
    return dict(
        starts=len(records),
        captures=len(reads),
        compared=active,
        methods=counts,
        gates=gates,
        versus_history_pp=contrasts,
        versus_geometry_pp=paired,
        versus_crop_pp=cropped,
    )


def group(rows):
    physical = [O.events(r, T.S.RAW) for r in rows]
    totals = {k: sum(v[k] for v in physical) for k in O.EVENTS}
    measured = [r["measurements"][T.S.RAW] for r in rows if r["measurements"][T.S.RAW]]
    seen = [r for r in rows if r["observed"]]
    changed = {
        k: sum(r["sources"][k] != r["sources"][T.exposure(T.mode(k))] for r in seen)
        for k in T.MOVING
    }
    all_conditions = {k: account(rows, k, effects=True) for k in T.CASES}
    strata = {}
    for label, has_geometry in (("empty", False), ("obstacle", True)):
        subset = [r for r in rows if bool(r["obstacles"]) == has_geometry]
        strata[label] = {
            k: account(subset, k, effects=False) for k in ("moved", "common", *T.MOVING)
        }
    for key in T.MOVING:
        if strata["empty"][key] != strata["empty"][T.mode(key)]:
            raise ValueError("moving no obstacle changed a decision")
    return dict(
        starts=len(rows),
        transfer=totals,
        post_contact=sum(bool(r["added_contact"]) for r in measured),
        stops=dict(
            Counter(
                r["reason"] or r["ledger"] or r["phase"]
                for r in measured
                if not r["verified"]
            )
        ),
        maximum_corner_difference_px=max(
            (r["projection_max_px"] for r in seen), default=None
        ),
        changed_readings=changed,
        optimized_checks=sum(len(r["single"]) for r in seen),
        history_fits=sum(
            data["methods"]["history"]["accepted"] for data in all_conditions.values()
        ),
        optimized_fits=sum(
            data["methods"]["learned"]["accepted"] for data in all_conditions.values()
        ),
        conditions=all_conditions,
        by_background=strata,
    )


def report(folder, pilot, inputs):
    groups = {}
    archives = {}
    for part in T.G.TEST:
        rows, archives[part] = T.load(folder, part, inputs, pilot)
        groups[part] = group(rows)
    return dict(
        format="static-depth-comparison-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        model_sha256=inputs.model_sha256,
        archives=archives,
        groups=groups,
        score=digest(Path(__file__).read_bytes()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    inputs = T.Inputs.load(a.model, a.pilot)
    data = report(a.root, a.pilot, inputs)
    print(save(a.output, canonical(data) + b"\n", a.verify))
    for part, g in data["groups"].items():
        print(part, g["transfer"])
        if part == "negative":
            continue
        for k in ("nominal", "moved", "common", "small_common", *T.MOVING):
            m = g["conditions"][k]["methods"]
            print(
                k,
                [
                    (
                        m[v]["true"],
                        m[v]["false"],
                        m[v]["inaccurate"],
                        m[v]["false_holds"],
                    )
                    for v in R.METHODS[1:]
                ],
            )


if __name__ == "__main__":
    main()
