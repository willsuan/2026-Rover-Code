"""Regenerate the registered camera outage comparison from the compact release."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from io import StringIO
from pathlib import Path

import numpy as np
from rover_dynamics.scores import paired
from rover_replay.records import canonical, digest, parse, seal

from .. import ledger as L, interventions

HERE = Path(__file__).with_name("evidence")
ARMS = (
    "hybrid",
    "incumbent",
    "forecast",
    "bridge",
    "lag",
    "blend",
    "geometric",
    "learned",
)
PARTS = dict(
    combined=256,
    repeat=256,
    ordinary=96,
    restored=96,
    braking=96,
    brief=64,
    stale=64,
    bands=48,
    soft=48,
    glare=48,
    blind=48,
    changed=48,
    raised=16,
    lowered=16,
    pitch=16,
)
UNPAIRED = ("combined", "repeat", "ordinary", "changed")
UNGAPPED = ("ordinary", "restored", "blind")
SPEED = ("hybrid", "forecast", "lag", "blend")
NEW_BRIDGE = ("hybrid", "bridge", "lag", "blend")
STATUS = {
    ".": "no_return",
    "H": "inhibited",
    "N": "disabled",
    "X": "expired",
    "O": "outside_range",
    "W": "weak",
    "I": "alignment_failed",
    "U": "unreliable",
    "D": "disagreement",
    "A": "accepted",
    "C": "capped",
}
CLOCKS = (
    "changed_ms",
    "image_delta_ms",
    "request_delta_ms",
    "first_gap_ms",
    "receipt_ms",
)
ERRORS = (
    "last_native_m",
    "last_m",
    "return_native_m",
    "return_m",
    "before_mps",
    "after_mps",
)
METRICS = ("shift_m", *ERRORS, "request_drop_mps", "speed_drop_mps")
EXTRA = (*CLOCKS, "anchor_support", "forecast_slots", "return_code", *METRICS)
HEADER = (*L.HEADER, *EXTRA)


def export(panels):
    stream = StringIO()
    writer = csv.writer(stream, lineterminator="\n")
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
    return stream.getvalue().encode("ascii")


def value(name, text):
    if not text:
        return None
    if name == "return_code":
        if text not in STATUS or text == ".":
            raise ValueError("unknown return status")
        return text
    if name in METRICS:
        x = float(text)
        if not (-100 < x < 100) or (name in ("shift_m", *ERRORS) and x < 0):
            raise ValueError("invalid gap diagnostic")
        return x
    x = int(text)
    if str(x) != text or x < 0 or (name in CLOCKS and (x % 100 or x > 8200)):
        raise ValueError("invalid observation clock")
    return x


def outage(part, index, begin, end):
    if part in UNGAPPED:
        if begin is not None or end is not None:
            raise ValueError("no bounded outage here")
        return 0
    if begin is None or end is None:
        raise ValueError("missing outage")
    shift = (index // 7) % 2 if part == "brief" else 0
    onset = begin - 100 * shift
    length = 1 + index % 7 if part == "brief" else 14 if part == "stale" else 8
    valid = (
        begin == 5800
        if part == "braking"
        else 1200 <= onset <= 5400 and onset % 200 == 0
    )
    if not valid or end != begin + 100 * length:
        raise ValueError("different outage length or timing")
    return length


def check(part, index, arm, z, extra):
    begin, end = extra["first_gap_ms"], extra["receipt_ms"]
    n = outage(part, index, begin, end)
    total = 0 if part == "blind" or z["declined"] else 83 - n
    if z["delivered"] != total or z["supported"] > max(0, total - 1 - int(n > 0)):
        raise ValueError("impossible adjacent support")
    # The shared arrival scorer expects 83 on uninterrupted clocks. Receipt and
    # adjacency counts for this variable-length outage are checked just above.
    schema = "blind" if part == "blind" else "ordinary"
    row = L.check(schema, arm, dict(z, delivered=83 if total else 0))
    row.update(extra, delivered=total)
    changed = row["changed_ms"]
    events = (row["image_delta_ms"], row["request_delta_ms"])
    if part in UNPAIRED and events != (None, None):
        raise ValueError("unmatched image intervention")
    interventions.clocks(*events)
    fields = ("anchor_support", "forecast_slots", "return_code", *METRICS)
    if not n or row["declined"]:
        if any(row[k] is not None for k in (*fields, "changed_ms")):
            raise ValueError("altered a blind, uninterrupted or refused history")
        return row
    if any(row[k] is None for k in fields):
        raise ValueError("incomplete return history")
    hold = row["hold_ms"] if row["hold_ms"] is not None else 8220
    used = row["forecast_slots"]
    supported = row["anchor_support"]
    if supported not in (0, 1):
        raise ValueError("invalid forecast history support")
    expected = 0
    if arm in SPEED and supported:
        expected = sum(begin + 100 * k < hold for k in range(min(9, n + 1)))
    if (
        used != expected
        or abs(row["before_mps"] - row["after_mps"]) > 0.300001 * min(n, used) / n
        or abs(row["last_native_m"] - row["last_m"]) > 0.030001 * min(n, used) + 1e-9
    ):
        raise ValueError("forecast beyond support, hold or validity period")
    code = row["return_code"]
    allowed = (
        "H"
        if end >= hold
        else "N"
        if arm in ("incumbent", "forecast")
        else "X"
        if n > 8
        else "OWIUDAC"
        if arm in NEW_BRIDGE
        else "OWA"
    )
    jump = row["shift_m"]
    if (
        code not in allowed
        or (code not in "AC" and jump != 0)
        or (arm in NEW_BRIDGE and jump > 0.16000001)
        or (code == "C" and abs(jump - 0.16) > 1e-9)
        or abs(row["return_native_m"] - row["return_m"]) > jump + used * 0.030001 + 1e-9
    ):
        raise ValueError("invalid camera translation or stale receipt")
    if changed is not None:
        possible = begin if used else end if code in "AC" else 8300
        if changed < 200 * ((possible + 199) // 200) or changed >= min(hold, 7200):
            raise ValueError("different requests before an available correction")
    return row


def pair(trial):
    control = trial["incumbent"]
    for z in trial.values():
        if any(
            z[k] != control[k]
            for k in (
                "first_gap_ms",
                "receipt_ms",
                "declined",
                "rerouted",
                "anchor_support",
            )
        ):
            raise ValueError("unmatched start or forecast history")
        changed = z["changed_ms"]
        if changed is None:
            fields = (
                *L.COUNTS,
                *L.TIMES,
                *L.QUANTITIES,
                "geometry",
                "peak_n",
                "end_m",
                "end_yaw_rad",
                "end_speed_mps",
                "end_turn_radps",
                "variation_mps",
                "tracking_m",
                "track_5_m",
            )
            if any(z[k] != control[k] for k in fields):
                raise ValueError("changed physics on identical requests")
        elif control["hold_ms"] is not None and control["hold_ms"] <= changed:
            raise ValueError("different command after the reference stopped")
        if z["return_code"] is None and any(z[k] != control[k] for k in L.FIELDS):
            raise ValueError("uninterrupted, blind or declined controls differ")


def read(data, pilot=False):
    lines = csv.reader(StringIO(data.decode("ascii")))
    if tuple(next(lines, ())) != HEADER:
        raise ValueError("changed gap outcome fields")
    panels = {}
    for part, n in PARTS.items():
        rows = []
        for index in range(2 if pilot else n):
            trial = {}
            for arm in ARMS:
                line = next(lines, [])
                if len(line) != len(HEADER) or line[:3] != [part, str(index), arm]:
                    raise ValueError("outage trial count or order")
                fields = dict(zip(HEADER, line, strict=True))
                z = {k: L.number(k, fields[k]) for k in L.FIELDS}
                extras = {k: value(k, fields[k]) for k in EXTRA}
                trial[arm] = check(part, index, arm, z, extras)
            pair(trial)
            rows.append(trial)
        panels[part] = rows
    if next(lines, None) is not None:
        raise ValueError("extra outage trials")
    return panels


def mechanism(rows, arm):
    drives = [r[arm] for r in rows if r[arm]["return_code"] is not None]
    if not drives:
        return None
    raw = {k: np.array([r[k] for r in drives]) for k in METRICS}

    def values(last, receipt, speed):
        return dict(last_m=raw[last], receipt_m=raw[receipt], speed_mps=raw[speed])

    after = values("last_m", "return_m", "after_mps")
    before = values("last_native_m", "return_native_m", "before_mps")
    difference = (
        paired(after, before)["candidate_minus_reference"] if len(drives) > 1 else None
    )
    statuses = Counter(r["return_code"] for r in drives)
    return dict(
        n=len(drives),
        supported=sum(r["anchor_support"] for r in drives),
        forecast_drives=sum(bool(r["forecast_slots"]) for r in drives),
        forecast_slots=sum(r["forecast_slots"] for r in drives),
        receipts={label: statuses[k] for k, label in STATUS.items() if k != "."},
        changed_requests=sum(r["changed_ms"] is not None for r in drives),
        slowing=sum(r["speed_drop_mps"] > 0 for r in drives),
        reducing=sum(r["request_drop_mps"] > 0 for r in drives),
        metrics={k: L.describe(v) for k, v in raw.items()},
        after_minus_native=difference,
    )


def summarize(rows):
    return dict(L.compare(rows, ARMS), gap={k: mechanism(rows, k) for k in ARMS})


def subset(rows, identifiers, include):
    keep = [i for i, r in enumerate(rows) if include(r["incumbent"])]
    if not keep:
        return None
    chosen = [rows[i] for i in keep]

    def flags(arm):
        return {k: np.array([r[arm][k] for r in chosen]) for k in ("success", "strike")}

    a, b = flags("hybrid"), flags("incumbent")
    ids = np.array([identifiers[i] for i in keep])
    return dict(
        n=len(chosen),
        ids=ids.tolist(),
        hybrid={k: int(v.sum()) for k, v in a.items()},
        incumbent={k: int(v.sum()) for k, v in b.items()},
        gains=ids[a["success"] & ~b["success"]].tolist(),
        losses=ids[b["success"] & ~a["success"]].tolist(),
        added=ids[a["strike"] & ~b["strike"]].tolist(),
        removed=ids[b["strike"] & ~a["strike"]].tolist(),
        change=paired(a, b)["candidate_minus_reference"] if len(keep) > 1 else None,
        gap={k: mechanism(chosen, k) for k in ARMS},
    )


def timings(rows):
    all_rows = rows["combined"] + rows["repeat"]
    ids = [
        f"{part}/{i}" for part in ("combined", "repeat") for i in range(len(rows[part]))
    ]
    labels = [f"braking/{i}" for i in range(len(rows["braking"]))]
    return dict(
        earlier=subset(all_rows, ids, lambda z: z["receipt_ms"] <= 5200),
        overlap=subset(all_rows, ids, lambda z: z["receipt_ms"] > 5200),
        slowing=subset(
            rows["braking"],
            labels,
            lambda z: z["speed_drop_mps"] is not None and z["speed_drop_mps"] > 0,
        ),
    )


def alternatives(rows):
    out = {}
    for part, panel in rows.items():
        if part in UNPAIRED:
            continue
        base = rows["combined"][: len(panel)]
        out[part] = {}
        for arm in ARMS:
            ref = [r[arm] for r in base]
            variant = [r[arm] for r in panel]
            events = [(z["image_delta_ms"], z["request_delta_ms"]) for z in variant]
            out[part][arm] = interventions.contrast(ref, variant, events)
    return out


def decision(primary, panels, overlap, pilot):
    arrival = primary["hybrid_minus"]["incumbent"]["all"]["success"]
    gaps = primary["gap"]["hybrid"]
    shift = gaps and gaps["after_minus_native"]
    error = shift and shift["speed_mps"]
    failed = []

    def veto(panel, what, ref="incumbent"):
        failed.append(dict(part=panel, reference=ref, reason=what))

    if arrival["interval95"][0] <= 0:
        veto("pooled", "arrival_lower_bound")
    if not error or error["interval95"][1] >= 0:
        veto("pooled", "speed_upper_bound", "native_on_same_drive")
    for name, block in (("pooled", primary), ("overlap", overlap)):
        target = block and block["gap"]["hybrid"]
        values = target and target["metrics"]
        if not values or values["last_m"]["p95"] > values["last_native_m"]["p95"]:
            veto(name, "worse_or_missing_p95", "native_on_same_drive")
    for name, block in {"pooled": primary, **panels}.items():
        scores = block["arms"]
        for arm in ARMS[1:] if name == "pooled" else ("incumbent",):
            if scores["hybrid"]["success"] < scores[arm]["success"]:
                veto(name, "fewer_arrivals", arm)
            if name == "pooled" and scores["hybrid"]["strike"] > scores[arm]["strike"]:
                veto(name, "more_strikes", arm)
        if name != "pooled" and block["hybrid_minus"]["incumbent"]["added"]:
            veto(name, "new_strike")
    return dict(
        primary=arrival,
        speed_error_change_mps=error,
        failed=failed,
        followup_simulation_only=not pilot and not failed,
    )


def examples(primary, rows):
    choices = {}
    n = len(rows["combined"])
    for key in ("gains", "losses", "added", "removed"):
        items = primary["hybrid_minus"]["incumbent"][key]
        if items:
            i = items[0]
            choices.setdefault(("combined" if i < n else "repeat", i % n), []).append(
                key
            )
    active = []
    shown = set()
    for i, row in enumerate(rows["braking"]):
        a, b = row["hybrid"], row["incumbent"]
        if not (
            b["speed_drop_mps"] is not None
            and b["speed_drop_mps"] > 0
            and a["return_code"] != "H"
            and b["return_code"] != "H"
        ):
            continue
        active.append(i)
        label = "gains" if a["success"] else "losses"
        if a["success"] != b["success"] and label not in shown:
            choices[("braking", i)] = [label, "slowing"]
            shown.add(label)
    if not shown and active:
        choices[("braking", active[0])] = ["slowing"]
    return [dict(part=p, index=i, roles=tags) for (p, i), tags in choices.items()]


def bindings(panels, origin):
    root = Path(__file__).parent.parent
    if (
        origin["requests"] != sum(map(len, panels.values()))
        or origin["decisions"]
        != sum(
            r["calls"]
            for rows in panels.values()
            for trial in rows
            for r in trial.values()
        )
        or origin["independent"]
        != sum(len(panels[k]) for k in ("combined", "repeat", "ordinary"))
        or set(origin["manifests"]) != set(PARTS)
        or len(set(origin["manifests"].values())) != len(PARTS)
        or origin["protocol"]
        != digest(Path(__file__).with_name("PROTOCOL.md").read_bytes())
        or origin["scorer"]
        != {
            p: digest((root / p).read_bytes())
            for p in (
                "ledger.py",
                "audit.py",
                "interventions.py",
                "hybrid/ledger.py",
                "hybrid/score.py",
            )
        }
    ):
        raise ValueError("different outage design, audit or counts")


def report(data, origin, pilot):
    rows = read(data, pilot)
    if not pilot or origin:
        bindings(rows, origin)
    panels = {part: summarize(v) for part, v in rows.items()}
    primary = summarize(rows["combined"] + rows["repeat"])
    timing = timings(rows)
    return dict(
        format="precision-gap-outcomes-1",
        scope="synthetic",
        pilot=pilot,
        origin=origin,
        csv=digest(data),
        bootstrap=dict(samples=4000, seed=2731, interval="paired_percentile_95"),
        panels=panels,
        pooled=primary,
        timing=timing,
        images=alternatives(rows),
        decision=decision(primary, panels, timing["overlap"], pilot),
        examples=examples(primary, rows),
    )


def save(folder, data, origin, pilot, verify):
    summary = canonical(L.rounded(report(data, origin, pilot))) + b"\n"
    hashes = f"{digest(data)}  {L.CSV}\n{digest(summary)}  {L.JSON}\n".encode("ascii")
    for name, blob in ((L.CSV, data), (L.JSON, summary), (L.SUMS, hashes)):
        if verify:
            if (folder / name).read_bytes() != blob:
                raise ValueError("changed recovery release " + name)
        else:
            seal(folder / name, blob)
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
