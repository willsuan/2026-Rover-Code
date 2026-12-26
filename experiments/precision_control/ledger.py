"""Regenerate paired comparisons from a small CSV without OpenCV or MuJoCo."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from io import StringIO
from pathlib import Path

import numpy as np
from rover_dynamics.scores import paired
from rover_replay.records import canonical, digest, parse, seal

HERE = Path(__file__).with_name("evidence")
CSV = "outcomes.csv"
JSON = "comparison.json"
SUMS = "SHA256SUMS"

# Independent copy of the public design. A changed capture counts as a new experiment.
PARTS = dict(
    combined=256,
    ordinary=128,
    restored=64,
    bands=64,
    soft=64,
    glare=64,
    blind=64,
    changed=64,
    raised=32,
    lowered=32,
    pitch=32,
)
ARMS = ("precision", "targeted", "keyframe", "local", "targeted_native", "incumbent")
FLAGS = ("success", "declined", "rerouted", "unsettled")
TIMES = {"hold_ms": 20, "first_ms": 2, "observed_ms": 20}
QUANTITIES = ("calls", "delivered", "supported")
DRIFT = (
    "pose_5_m",
    "pose_8_2_m",
    "mean_first_m",
    "mean_later_m",
    "map_decisions_m",
    "map_end_m",
    "track_5_m",
)
MEASURES = (
    "end_m",
    "end_yaw_rad",
    "end_speed_mps",
    "end_turn_radps",
    "variation_mps",
    "tracking_m",
    *DRIFT,
)
LIMIT = dict(
    end_m=0.08, end_yaw_rad=0.08, end_speed_mps=0.025, end_turn_radps=0.04, peak_n=1.0
)
COUNTS = (*FLAGS, "strike", "held_after_start", "missed", "late", "tilt_hold")
FIELDS = (*FLAGS, "reason", *TIMES, "geometry", *QUANTITIES, "peak_n", *MEASURES)
HEADER = ("part", "index", "arm", *FIELDS)


def encode(name, x):
    if x is None:
        return ""
    if name in FLAGS:
        return str(int(x))
    if name not in (*MEASURES, "peak_n"):
        return str(x)
    compact = f"{x:.6f}".rstrip("0").rstrip(".")
    # A rounded label must never move across its strict decision boundary.
    if name in LIMIT and (float(compact) > LIMIT[name]) != (x > LIMIT[name]):
        return repr(float(x))
    return compact


def export(panels):
    result = StringIO()
    writer = csv.writer(result, lineterminator="\n")
    writer.writerow(HEADER)
    for part in PARTS:
        for i, trial in enumerate(panels[part]):
            for arm in ARMS:
                writer.writerow(
                    [part, i, arm, *(encode(k, trial[arm][k]) for k in FIELDS)]
                )
    return result.getvalue().encode("ascii")


def number(k, text):
    if k in FLAGS:
        if text not in ("0", "1"):
            raise ValueError("invalid outcome flag")
        return text == "1"
    if k in ("reason", "geometry"):
        return text
    if not text and (k in TIMES or k in DRIFT):
        return None
    if k in TIMES or k in QUANTITIES:
        value = int(text)
        if str(value) != text or not 0 <= value <= 8200 or value % TIMES.get(k, 1):
            raise ValueError("invalid clock or count")
        return value
    value = float(text)
    if not 0 <= value < float("inf") or encode(k, value) != text:
        raise ValueError("invalid measured value")
    return value


def check(part, arm, row):
    declined = row["declined"]
    held, first, seen = (row[k] for k in TIMES)
    reason = row["reason"]
    hit = first is not None
    if (
        declined != (held == 0)
        or (held is None) != (reason == "")
        or (declined and (row["rerouted"] or reason in ("contact", "tilt")))
        or any((row[k] is None) != declined for k in DRIFT)
        or (held and reason not in ("contact", "tilt"))
        or (reason == "contact" and seen != held)
        or (
            seen is not None
            and (not hit or first > seen or held is None or held > seen)
        )
        or (reason == "tilt" and seen == held)
        or hit != (row["peak_n"] > 1.0)
        or hit != bool(row["geometry"])
    ):
        raise ValueError("inconsistent decline, latch or contact")
    moving = min(7200, 8200 if held is None else held)
    full = 83 if part in ("ordinary", "restored") else 75
    delivered = (
        (full + 1) // 2
        if arm in ("precision", "keyframe", "weighted", "direct")
        else full
    )
    if declined or arm == "local" or part == "blind":
        delivered = 0
    if (
        row["calls"] != (moving + 199) // 200
        or row["delivered"] != delivered
        or row["supported"] > max(0, delivered - 1)
    ):
        raise ValueError("unexpected observation or decision count")
    unsettled = row["end_speed_mps"] > 0.025 or row["end_turn_radps"] > 0.04
    good = (
        held is None
        and not hit
        and not unsettled
        and row["end_m"] <= 0.08
        and row["end_yaw_rad"] <= 0.08
    )
    if row["success"] != good or row["unsettled"] != unsettled:
        raise ValueError("outcome does not match fixed criteria")
    return dict(
        row,
        strike=hit,
        held_after_start=held is not None and held > 0,
        missed=hit and seen is None,
        late=seen is not None and seen > first,
        tilt_hold=reason == "tilt",
    )


def read(data, pilot=False):
    source = csv.reader(StringIO(data.decode("ascii")))
    if tuple(next(source, ())) != HEADER:
        raise ValueError("CSV fields")
    panels = {}
    for part, n in PARTS.items():
        rows = []
        for i in range(2 if pilot else n):
            trial = {}
            for arm in ARMS:
                fields = next(source, [])
                if fields[:3] != [part, str(i), arm]:
                    raise ValueError("changed or reordered request")
                values = {
                    k: number(k, v) for k, v in zip(FIELDS, fields[3:], strict=True)
                }
                trial[arm] = check(part, arm, values)
            if len({(r["declined"], r["rerouted"]) for r in trial.values()}) != 1:
                raise ValueError("unmatched surveys")
            if (
                part not in ("combined", "ordinary", "changed")
                and trial["local"] != panels["combined"][i]["local"]
            ):
                raise ValueError("local control depends on appearance")
            if part == "blind" and any(
                trial[k] != trial["local"] for k in ("precision", "keyframe")
            ):
                raise ValueError("blind sparse policy differs from its prior")
            rows.append(trial)
        panels[part] = rows
    if next(source, None) is not None:
        raise ValueError("extra outcome")
    return panels


def describe(x):
    return dict(
        mean=float(np.mean(x)),
        median=float(np.median(x)),
        p95=float(np.percentile(x, 95)),
        worst=float(x.max()),
    )


def compare(rows, policies=ARMS):
    candidate = policies[0]
    started = np.array([not r[candidate]["declined"] for r in rows])
    n = int(started.sum())
    counts = {}
    measures = {}
    arms = {}
    for arm in policies:
        records = [r[arm] for r in rows]
        flags = {k: np.array([r[k] for r in records]) for k in COUNTS}
        values = {
            k: np.array([r[k] for r in records if not r["declined"]]) for k in MEASURES
        }
        sums = {k: sum(r[k] for r in records) for k in QUANTITIES}
        arms[arm] = dict(
            **{k: int(v.sum()) for k, v in flags.items()},
            **sums,
            departures={k: describe(v) for k, v in values.items()} if n else None,
        )
        counts[arm] = {
            k: flags[k] for k in ("success", "strike", "held_after_start", "unsettled")
        }
        measures[arm] = values
    main = counts[candidate]
    results = {}
    for ref in policies[1:]:
        other = counts[ref]

        def only(key, positive):
            return np.flatnonzero(
                (main[key] & ~other[key]) if positive else (other[key] & ~main[key])
            ).tolist()

        results[ref] = dict(
            gains=only("success", True),
            losses=only("success", False),
            added=only("strike", True),
            removed=only("strike", False),
            all=paired(main, other)["candidate_minus_reference"],
            departures=paired(measures[candidate], measures[ref])[
                "candidate_minus_reference"
            ]
            if n >= 2
            else None,
        )
    refusals = Counter(
        row[candidate]["reason"] for row in rows if row[candidate]["declined"]
    )
    return dict(
        requests=len(rows),
        started=n,
        refusals=dict(refusals),
        arms=arms,
        **{candidate + "_minus": results},
    )


def decision(results, pilot):
    main = results["combined"]["precision_minus"]["targeted"]["all"]["success"]
    lower = main["interval95"][0]
    checks = []
    for part, data in results.items():
        arms = data["arms"]
        selected = arms["precision"]
        refs = (
            ("targeted", "incumbent", "keyframe", "targeted_native")
            if part == "combined"
            else ("targeted", "incumbent")
        )
        for ref in refs:
            baseline = arms[ref]
            failures = []
            if part == "combined" and ref == "targeted" and lower <= 0:
                failures.append("lower_bound")
            if selected["success"] < baseline["success"]:
                failures.append("fewer_arrivals")
            if selected["strike"] > baseline["strike"]:
                failures.append("more_strikes")
            if failures:
                checks.append(dict(part=part, reference=ref, failures=failures))
    return dict(
        primary=main, failed=checks, followup_simulation_only=not pilot and not checks
    )


def examples(panels, results):
    # Fixed illustrative rule in REVIEW.md. No ranking on size of the improvement.
    chosen = {}
    for part in ("combined", "glare", "blind"):
        selected = {}

        def tag(i, key):
            selected.setdefault(i, []).append(key)

        differences = results[part]["precision_minus"]["targeted"]
        for key in (
            ("gains", "losses", "added", "removed")
            if part == "combined"
            else ("losses",)
        ):
            ids = differences[key]
            if ids:
                tag(ids[0], key)
        if not selected:
            for i, r in enumerate(panels[part]):
                z = r["precision"]
                if not z["declined"] and (part == "combined" or not z["success"]):
                    tag(i, "departure" if part == "combined" else "failure")
                    break
        chosen[part] = [dict(index=i, roles=labels) for i, labels in selected.items()]
    return chosen


def bindings(panels, origin):
    # This checks identities and counts in the compact release. Rebuilding the
    # referenced solver traces still requires the generation and scoring steps.
    requests = sum(map(len, panels.values()))
    bases = len(panels["combined"]) + len(panels["ordinary"])
    decisions = sum(
        v["calls"] for rows in panels.values() for trial in rows for v in trial.values()
    )
    if (
        origin["requests"] != requests
        or origin["independent"] != bases
        or origin["appearance_checks"] != requests - bases - len(panels["changed"])
        or origin["decisions"] != decisions
        or set(origin["manifests"]) != set(PARTS)
        or len(set(origin["manifests"].values())) != len(PARTS)
        or origin["protocol"]
        != digest(Path(__file__).with_name("PROTOCOL.md").read_bytes())
        or origin["scorer"]
        != {
            k: digest(Path(__file__).with_name(k).read_bytes())
            for k in ("audit.py", "ledger.py", "score.py", "REVIEW.md")
        }
    ):
        raise ValueError("different evaluation design or counts")


def report(data, origin, pilot):
    panels = read(data, pilot)
    if not pilot or origin:
        bindings(panels, origin)
    results = {part: compare(rows) for part, rows in panels.items()}
    return dict(
        format="precision-control-outcomes-1",
        scope="synthetic",
        pilot=pilot,
        bootstrap=dict(samples=4000, seed=2731, interval="paired_percentile_95"),
        origin=origin,
        csv=digest(data),
        panels=results,
        decision=decision(results, pilot),
        examples=examples(panels, results),
    )


def rounded(value):
    # Ignore platform-specific last bits of quantile interpolation in the report.
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return round(value, 10) if isinstance(value, float) else value


def payload(data, origin, pilot):
    summary = canonical(rounded(report(data, origin, pilot))) + b"\n"
    checks = f"{digest(data)}  {CSV}\n{digest(summary)}  {JSON}\n".encode("ascii")
    return {CSV: data, JSON: summary, SUMS: checks}


def save(folder, data, origin, pilot, verify):
    blobs = payload(data, origin, pilot)
    for name, raw in blobs.items():
        dest = folder / name
        if verify:
            if dest.read_bytes() != raw:
                raise ValueError("changed ledger " + name)
        else:
            seal(dest, raw)
    return digest(blobs[JSON])


def verify(folder, pilot=False):
    data = (folder / CSV).read_bytes()
    summary = parse((folder / JSON).read_bytes())
    return save(folder, data, summary["origin"], pilot, True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=HERE)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    print(verify(args.folder, args.pilot))


if __name__ == "__main__":
    main()
