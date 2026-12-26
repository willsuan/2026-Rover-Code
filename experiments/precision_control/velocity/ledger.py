"""Recalculate the velocity comparison from the released paired outcomes."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from io import StringIO
from pathlib import Path

import numpy as np

from rover_dynamics.scores import paired
from rover_replay.records import canonical, digest, parse, seal

from .. import ledger as L

HERE = Path(__file__).with_name("evidence")
ARMS = ("weighted", "direct", "precision", "targeted_native", "incumbent")
PARTS = dict(
    combined=192,
    repeat=192,
    ordinary=96,
    restored=32,
    bands=32,
    soft=32,
    glare=64,
    blind=32,
    changed=32,
    raised=16,
    lowered=16,
    pitch=16,
)
STATUS = dict(
    M="missing",
    N="no_anchor",
    S="stale",
    I="invalid",
    W="weak",
    A="accepted",
    C="capped",
    H="held",
    D="declined",
)
EXTRA = ("status", "before_mps", "after_mps")
HEADER = (*L.HEADER, *EXTRA)


def export(panels):
    result = StringIO()
    writer = csv.writer(result, lineterminator="\n")
    writer.writerow(HEADER)
    for part in PARTS:
        for i, trial in enumerate(panels[part]):
            for arm in ARMS:
                row = trial[arm]
                writer.writerow(
                    [
                        part,
                        i,
                        arm,
                        *(L.encode(k, row[k]) for k in L.FIELDS),
                        *(row.get(k) for k in EXTRA),
                    ]
                )
    return result.getvalue().encode("ascii")


def delivery(part, codes):
    if part in ("ordinary", "restored"):
        return not any(c in "MS" for c in codes)
    if part == "blind":
        return all(c == "M" for c in codes)
    # The generator drops four consecutive even slots with the first
    # missing at an index from 6 to 27 on this 200 ms clock.
    return any(
        all(
            (code == "M") == (start <= i < start + 4)
            and (code != "S" or i == start + 4)
            for i, code in enumerate(codes, 1)
        )
        for start in range(6, 28)
    )


def check(part, arm, row, fields):
    if arm not in ARMS[:2]:
        if any(fields):
            raise ValueError("unsupported optical update on a control")
        return row
    status, before, after = fields
    count = max(0, row["calls"] - 1)
    stop = "D" if row["declined"] else "H"
    if (
        len(status) != 35
        or status[count:] != stop * (35 - count)
        or any(code not in STATUS or code in "HD" for code in status[:count])
        or not delivery(part, status[:count])
        or bool(count) != bool(before)
        or bool(count) != bool(after)
    ):
        raise ValueError("invalid support, hold or velocity window")
    if count:
        a, b = float(before), float(after)
        accepted = sum(c in "AC" for c in status)
        if (
            not 0 <= a < 100
            or not 0 <= b < 100
            or abs(a - b) > 0.300001 * accepted / count
        ):
            raise ValueError(
                "invalid velocity errors or changed speed without optical support"
            )
    else:
        a = b = None
    return dict(row, status=status, before_mps=a, after_mps=b)


def read(data, pilot=False):
    source = csv.reader(StringIO(data.decode("ascii")))
    if tuple(next(source, ())) != HEADER:
        raise ValueError("different velocity fields")
    panels = {}
    for part, n in PARTS.items():
        panel = []
        for i in range(2 if pilot else n):
            trial = {}
            for arm in ARMS:
                fields = next(source, [])
                if fields[:3] != [part, str(i), arm] or len(fields) != len(HEADER):
                    raise ValueError("velocity trial count, order or fields")
                z = {
                    k: L.number(k, v)
                    for k, v in zip(L.FIELDS, fields[3:-3], strict=True)
                }
                row = check(part, arm, L.check(part, arm, z), fields[-3:])
                trial[arm] = row
            if len({(z["declined"], z["rerouted"]) for z in trial.values()}) != 1:
                raise ValueError("unpaired survey")
            if part == "blind":
                for arm in ARMS[:2]:
                    if any(trial[arm][k] != v for k, v in trial["precision"].items()):
                        raise ValueError("blind update changed a drive")
            if part not in ("combined", "repeat", "ordinary", "changed") and any(
                trial["precision"][k] != panels["combined"][i]["precision"][k]
                for k in ("declined", "rerouted")
            ):
                raise ValueError("appearance altered the survey")
            panel.append(trial)
        panels[part] = panel
    if next(source, None) is not None:
        raise ValueError("extra velocity row")
    return panels


def mechanism(rows, arm):
    all_rows = [r[arm] for r in rows]
    used = [r for r in all_rows if r["before_mps"] is not None]
    before = np.asarray([r["before_mps"] for r in used])
    after = np.asarray([r["after_mps"] for r in used])
    reasons = Counter("".join(r["status"] for r in all_rows))
    ages = Counter()
    for r in all_rows:
        last = None
        for j, k in enumerate(r["status"]):
            if k in "HD":
                break
            if k in "AC":
                last = j
            age = (
                str((j - last) * 200) if last is not None and j - last < 10 else "none"
            )
            ages[age] += 1
    contrast = (
        paired(dict(error=after), dict(error=before))["candidate_minus_reference"][
            "error"
        ]
        if len(used) > 1
        else None
    )
    return dict(
        used=len(used),
        excluded=len(all_rows) - len(used),
        intervals=2 * sum(r["calls"] - 1 for r in used),
        windows={label: reasons[code] for code, label in STATUS.items()},
        age_in_history_ms=dict(ages),
        before_mps=L.describe(before) if used else None,
        after_mps=L.describe(after) if used else None,
        after_minus_before_mps=contrast,
    )


def summarize(rows):
    result = L.compare(rows, ARMS)
    result["velocity"] = {a: mechanism(rows, a) for a in ARMS[:2]}
    return result


def decision(primary, panels, pilot):
    arrival = primary["weighted_minus"]["precision"]["all"]["success"]
    error = primary["velocity"]["weighted"]["after_minus_before_mps"]
    failures = []
    if arrival["interval95"][0] <= 0:
        failures.append(
            dict(part="pooled", reason="arrival_lower_bound", reference="precision")
        )
    if not error or error["interval95"][1] >= 0:
        failures.append(
            dict(
                part="pooled",
                reason="velocity_upper_bound",
                reference="prior_on_same_history",
            )
        )
    for part, result in {"pooled": primary, **panels}.items():
        arms = result["arms"]
        refs = (
            ARMS[1:]
            if part == "pooled"
            else ARMS[2:]
            if part == "ordinary"
            else ("precision",)
        )
        for ref in refs:
            if arms["weighted"]["success"] < arms[ref]["success"]:
                failures.append(dict(part=part, reason="fewer_arrivals", reference=ref))
            if arms["weighted"]["strike"] > arms[ref]["strike"]:
                failures.append(dict(part=part, reason="more_strikes", reference=ref))
    return dict(
        primary=arrival,
        speed_error_change_mps=error,
        failed=failures,
        followup_simulation_only=not pilot and not failures,
    )


def examples(primary, n):
    contrast = primary["weighted_minus"]["precision"]
    choices = {}
    for role in ("gains", "losses", "added", "removed"):
        if contrast[role]:
            i = contrast[role][0]
            choices.setdefault(i, []).append(role)
    return [
        dict(part="combined" if i < n else "repeat", index=i % n, roles=roles)
        for i, roles in choices.items()
    ]


def report(data, origin, pilot):
    panels = read(data, pilot)
    if not pilot or origin:
        root = Path(__file__).parent.parent
        if (
            origin["requests"] != sum(map(len, panels.values()))
            or origin["decisions"]
            != sum(
                v["calls"]
                for rows in panels.values()
                for row in rows
                for v in row.values()
            )
            or origin["independent"]
            != sum(len(panels[k]) for k in ("combined", "repeat", "ordinary"))
            or set(origin["manifests"]) != set(PARTS)
            or len(set(origin["manifests"].values())) != len(PARTS)
            or origin["protocol"] != digest((root / "VELOCITY.md").read_bytes())
            or origin["scorer"]
            != {
                k: digest((root / k).read_bytes())
                for k in (
                    "audit.py",
                    "ledger.py",
                    "velocity/score.py",
                    "velocity/ledger.py",
                )
            }
        ):
            raise ValueError("velocity release identity or totals changed")
    first, second = panels["combined"], panels["repeat"]
    primary = summarize(first + second)
    stats = {k: summarize(z) for k, z in panels.items()}
    return dict(
        format="precision-velocity-outcomes-1",
        scope="synthetic",
        pilot=pilot,
        bootstrap=dict(samples=4000, seed=2731, interval="paired_percentile_95"),
        origin=origin,
        csv=digest(data),
        panels=stats,
        pooled=primary,
        decision=decision(primary, stats, pilot),
        examples=examples(primary, len(first)),
    )


def save(folder, data, origin, pilot, verify):
    summary = canonical(L.rounded(report(data, origin, pilot))) + b"\n"
    checks = f"{digest(data)}  {L.CSV}\n{digest(summary)}  {L.JSON}\n".encode("ascii")
    for name, raw in ((L.CSV, data), (L.JSON, summary), (L.SUMS, checks)):
        dest = folder / name
        if verify:
            if dest.read_bytes() != raw:
                raise ValueError("different velocity ledger " + name)
        else:
            seal(dest, raw)
    return digest(summary)


def verify(folder, pilot=False):
    doc = parse((folder / L.JSON).read_bytes())
    return save(folder, (folder / L.CSV).read_bytes(), doc["origin"], pilot, True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=HERE)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    print(verify(args.folder, args.pilot))


if __name__ == "__main__":
    main()
