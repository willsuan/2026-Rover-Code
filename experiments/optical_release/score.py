"""Compare jaw recovery, pre-grasp predictions and post-transfer optical evidence."""

from __future__ import annotations

from collections import Counter
import argparse
from math import remainder, pi, degrees
from pathlib import Path

import numpy as np
from active_grasp.summary import estimate
from grasp_revisit.recording import save
from rover_replay.records import canonical, digest

from . import calibrate as C, detector as D, trial as T

METHODS = (
    "jaw",
    "jaw_prediction",
    "jaw_prediction_interval",
    "single",
    "optical",
    "optical_interval",
    "jaw_optical",
    "jaw_fixed",
    "jaw_interval",
)
PRIMARY = "jaw_interval"
STATES = (
    "confirmed",
    "outside",
    "ambiguous",
    "unavailable",
    "jaw_unconfirmed",
    "withheld",
)
METRICS = ("true", "false", "missed", "confirmed")


def require_jaw(state, jaw):
    if jaw is None:
        return "unavailable"
    return state if jaw else "jaw_unconfirmed"


def decisions(point, selection, jaw, view, profile):
    """Read only observable quantities and the separate release prediction."""
    if selection is None:
        return dict.fromkeys(METHODS, "withheld")
    point = D.marker(point)
    predicted = selection["error_mm"]
    predictive = "confirmed" if predicted <= 5.0 else "outside"
    radius = selection["radius_mm"]
    strict = (
        "confirmed"
        if predicted + radius <= 5
        else "outside"
        if predicted - radius > 5
        else "ambiguous"
    )
    estimates = view["estimates"] if view else {}
    paired = estimates.get("paired")
    single = D.classify(estimates.get("single"), point, 0.0)
    optical = D.classify(paired, point, 0.0)
    fixed = D.classify(paired, point, profile["fixed_mm"])
    interval = D.classify(paired, point, C.radius(view, profile))
    return dict(
        jaw=require_jaw("confirmed", jaw),
        jaw_prediction=require_jaw(predictive, jaw),
        jaw_prediction_interval=require_jaw(strict, jaw),
        single=single,
        optical=optical,
        optical_interval=interval,
        jaw_optical=require_jaw(optical, jaw),
        jaw_fixed=require_jaw(fixed, jaw),
        jaw_interval=require_jaw(interval, jaw),
    )


def outcome(row, key, profile):
    m = row["measurements"][key] or {}
    plan = row["plan"]
    return decisions(
        plan["marker_mm"], plan["selection"], m.get("jaw"), m.get("view"), profile
    )


def stats(values):
    if not values:
        return None
    a = np.array(values, float)
    return dict(
        n=len(values),
        mean=float(a.mean()),
        p50=float(np.median(a)),
        p95=float(np.quantile(a, 0.95)),
        maximum=float(a.max()),
    )


def location(records, method):
    errors = []
    angles = []
    for v in records:
        e = C.error(v, method)
        if e is not None:
            errors.append(e)
            yaw = v["view"]["estimates"][method]["yaw_rad"]
            angles.append(degrees(abs(remainder(yaw - v["truth"]["yaw_rad"], 2 * pi))))
    return dict(available=len(errors), error_mm=stats(errors), yaw_deg=stats(angles))


def localize(records, profile):
    views = [v for v in records if v and v["view"]]
    by = Counter(v["view"]["status"] for v in views)
    eligible = [v for v in views if v["view"]["status"] == "available"]
    errors = [C.error(v, "paired") for v in eligible]
    radius = [C.radius(v["view"], profile) for v in eligible]
    matched = {}
    for k in D.METHODS[:-1]:
        deltas = []
        for v, e in zip(eligible, errors, strict=True):
            other = C.error(v, k)
            if other is not None:
                deltas.append(e - other)
        matched[k] = dict(
            n=len(deltas), effect_mm=estimate(deltas, percent=False) if deltas else None
        )
    return dict(
        measured=len(views),
        status=dict(by),
        methods={k: location(views, k) for k in D.METHODS},
        paired_minus=matched,
        radius_mm=stats(radius),
        fixed_covered=sum(e <= profile["fixed_mm"] for e in errors),
        scaled_covered=sum(e <= r for e, r in zip(errors, radius, strict=True)),
        available=len(eligible),
    )


def joint_coverage(rows, profile):
    eligible = [v for row in rows if (v := C.maxima(row)) is not None]
    return dict(
        starts=len(rows),
        available=len(eligible),
        fixed=int(sum(v[0] <= profile["fixed_mm"] for v in eligible)),
        scaled=int(sum(v[1] <= profile["multiplier"] for v in eligible)),
    )


def tabulate(states, truth):
    confirmed = np.array([s == "confirmed" for s in states], bool)
    effects = dict(
        confirmed=confirmed,
        true=confirmed & truth,
        false=confirmed & ~truth,
        missed=~confirmed & truth,
    )
    values = {k: int(v.sum()) for k, v in effects.items()}
    values.update({k: states.count(k) for k in STATES[1:]})
    if sum(values[k] for k in STATES) != len(states):
        raise ValueError("incomplete outcome ledger")
    return values, effects


def compare(rows, key, profile):
    observed = [r["measurements"][key] for r in rows]
    flags = [T.events(r, key) for r in rows]
    measured = {k: sum(x[k] for x in flags) for k in T.EVENTS}
    truth = np.array([x["within_5"] for x in flags], bool)
    answers = [outcome(r, key, profile) for r in rows]
    tallies = {}
    trails = {}
    for k in METHODS:
        states = [record[k] for record in answers]
        tallies[k], trails[k] = tabulate(states, truth)
    contrasts = {}
    for k in METHODS:
        if k == PRIMARY:
            continue
        contrasts[k] = {
            v: estimate(trails[PRIMARY][v].astype(int) - trails[k][v].astype(int))
            for v in METRICS
        }
    false_jaw = trails["jaw"]["false"]
    hit_jaw = trails["jaw"]["true"]
    return dict(
        starts=len(rows),
        transfer=measured,
        stop_reasons=dict(
            Counter(
                (v["reason"] or v["ledger"] or v["phase"])
                for v in observed
                if v and not v["verified"]
            )
        ),
        prior_ledger_verified=sum(
            v is not None and v["ledger"] == "verified" for v in observed
        ),
        post_contact=sum(v is not None and bool(v["added_contact"]) for v in observed),
        methods=tallies,
        paired_pp=contrasts,
        false_jaw_review=dict(
            Counter(
                a[PRIMARY]
                for a, is_false in zip(answers, false_jaw, strict=True)
                if is_false
            )
        ),
        true_jaw_review=dict(
            Counter(
                a[PRIMARY]
                for a, is_true in zip(answers, hit_jaw, strict=True)
                if is_true
            )
        ),
        localization=localize(observed, profile),
    )


def report(folder, readers, pilot):
    profile = C.profile(folder, readers, pilot)
    raw = (folder / "limits.json").read_bytes()
    if raw != canonical(profile) + b"\n":
        raise ValueError("different calibration measurements")
    groups = {}
    for part in T.SIZES:
        if part == "calibration":
            continue
        rows, manifest = T.load(folder, part, readers, pilot)
        conditions = {}
        for key in T.ALL:
            selected = [r for r in rows if key in r["measurements"]]
            if selected:
                conditions[key] = compare(selected, key, profile)
        groups[part] = dict(
            archive=manifest,
            joint_coverage=joint_coverage(rows, profile),
            conditions=conditions,
        )
    return dict(
        format="optical-release-results-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        profile=profile,
        limits=digest(raw),
        primary=PRIMARY,
        groups=groups,
        score=digest(Path(__file__).read_bytes()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    data = report(a.root, T.E.Readers.load(), a.pilot)
    print(save(a.output, canonical(data) + b"\n", a.verify))
    for part, v in data["groups"].items():
        for k, q in v["conditions"].items():
            print(
                part,
                k,
                q["starts"],
                q["transfer"]["within_5"],
                [
                    (q["methods"][j]["true"], q["methods"][j]["false"])
                    for j in ("jaw", "optical", PRIMARY)
                ],
            )


if __name__ == "__main__":
    main()
