"""Measure the stages of one recorded halt. No output or device integration."""

from __future__ import annotations

import csv
import io
from ..records import canonical, digest, finite, identifier, natural, parse


FIELDS = (
    "ms",
    "trigger",
    "eligible",
    "drive_active",
    "arm_active",
    "arm_supported",
    "travel_m",
    "speed_mps",
    "tip_speed_mps",
)


def validate(cfg):
    keys = {
        "schema",
        "mode",
        "source",
        "epoch",
        "case",
        "review",
        "rails",
        "clock_error_ms",
        "max_gap_ms",
        "rest_ms",
        "speed_threshold_mps",
        "tip_threshold_mps",
        "max_stop_ms",
        "max_path_m",
        "input_meter",
        "output_meter",
        "motion_meter",
    }
    if not isinstance(cfg, dict) or set(cfg) != keys or cfg["schema"] != "stop-v1":
        raise ValueError("halt_schema")
    if cfg["mode"] not in ("hold", "cut") or cfg["source"] not in (
        "recording",
        "generated",
    ):
        raise ValueError("case")
    identifier(cfg["case"])
    if cfg["review"] is not None:
        identifier(cfg["review"])
    if (
        len(
            {
                identifier(cfg[k])
                for k in ("input_meter", "output_meter", "motion_meter")
            }
        )
        != 3
    ):
        raise ValueError("witness_identity")
    if (
        not isinstance(cfg["rails"], list)
        or not cfg["rails"]
        or len({identifier(p) for p in cfg["rails"]}) != len(cfg["rails"])
    ):
        raise ValueError("supply_inventory")
    natural(cfg["epoch"], 1)
    natural(cfg["clock_error_ms"], 0, 100)
    natural(cfg["max_gap_ms"], 1, 500)
    natural(cfg["rest_ms"], 1, 60000)
    if cfg["max_stop_ms"] is not None:
        natural(cfg["max_stop_ms"], 1, 60000)
    if cfg["max_path_m"] is not None and (
        not finite(cfg["max_path_m"]) or cfg["max_path_m"] <= 0.0
    ):
        raise ValueError("path_limit")
    if (
        not finite(cfg["speed_threshold_mps"], cfg["tip_threshold_mps"])
        or min(cfg["speed_threshold_mps"], cfg["tip_threshold_mps"]) <= 0
    ):
        raise ValueError("rest_threshold")


def inspect(raw, profile):
    cfg = parse(profile)
    validate(cfg)
    rails = tuple("powered_" + key for key in cfg["rails"])
    fields = FIELDS + rails
    reader = csv.reader(io.StringIO(raw.decode("utf8")), strict=True)
    if tuple(next(reader, ())) != fields:
        raise ValueError("columns")
    data = []
    for row in reader:
        if len(row) != len(fields):
            raise ValueError("row_length")
        item = dict(zip(fields, row))
        for k in (*FIELDS[1:6], *rails):
            if item[k] not in ("0", "1"):
                raise ValueError("binary_state")
            item[k] = item[k] == "1"
        item["ms"] = natural(int(item["ms"]))
        for k in FIELDS[6:]:
            value = float(item[k])
            if not finite(value) or k == "travel_m" and value < 0.0:
                raise ValueError("motion_sample")
            item[k] = value
        data.append(item)
    if len(data) < 3 or any(
        b["ms"] <= a["ms"] or b["travel_m"] < a["travel_m"]
        for a, b in zip(data, data[1:])
    ):
        raise ValueError("sample_sequence")
    transitions = [
        i for i in range(1, len(data)) if data[i]["trigger"] != data[i - 1]["trigger"]
    ]
    if data[0]["trigger"] or not transitions or len(transitions) > 2:
        raise ValueError("one_trigger_per_case")
    begin = transitions[0]
    before = data[begin - 1]
    windows = data[begin:]
    t0 = before["ms"]
    uncertainty = 2 * cfg["clock_error_ms"]
    issues = []
    gap = max(b["ms"] - a["ms"] for a, b in zip(data, data[1:]))
    if gap > cfg["max_gap_ms"]:
        issues.append("sampling_gap")
    if not cfg["review"] or cfg["max_stop_ms"] is None or cfg["max_path_m"] is None:
        issues.append("unreviewed_limits")

    def rest(x):
        return (
            abs(x["speed_mps"]) <= cfg["speed_threshold_mps"]
            and abs(x["tip_speed_mps"]) <= cfg["tip_threshold_mps"]
        )

    if (
        not before["eligible"]
        or not (before["drive_active"] or before["arm_active"])
        or rest(before)
    ):
        issues.append("no_active_baseline")
    if not all(x["arm_supported"] for x in windows):
        issues.append("support_uncertain")
    release = transitions[1] if len(transitions) == 2 else None
    if (
        release is None
        or data[-1]["ms"] - data[release]["ms"] - uncertainty < cfg["rest_ms"]
    ):
        issues.append("release_unobserved")
    if release is not None and any(
        x["eligible"] or x["drive_active"] or x["arm_active"] for x in data[release:]
    ):
        issues.append("restart_after_release")
    off = {}
    check = ("eligible", "drive_active", "arm_active") + (
        rails if cfg["mode"] == "cut" else ()
    )
    for k in check:
        seen = next((i for i, x in enumerate(windows) if not x[k]), None)
        off[k] = windows[seen]["ms"] - t0 + uncertainty if seen is not None else None
        if seen is None:
            issues.append("never_off_" + k)
        elif any(row[k] for row in windows[seen:]):
            issues.append("reactivation_" + k)
    if cfg["mode"] == "cut":
        for rail in rails:
            if not before[rail]:
                issues.append("unobserved_source_" + rail)
    stopped_since = None
    sustained = None
    for x in windows:
        if rest(x):
            if stopped_since is None:
                stopped_since = x["ms"]
            if x["ms"] - stopped_since - uncertainty >= cfg["rest_ms"]:
                sustained = stopped_since
        else:
            if sustained is not None:
                issues.append("motion_after_rest")
            stopped_since = None
            sustained = None
    if sustained is None:
        issues.append("no_sustained_rest")
    if release is not None and (
        sustained is None
        or data[release]["ms"] - sustained - uncertainty < cfg["rest_ms"]
    ):
        issues.append("release_before_confirmed_rest")
    interval = sustained - t0 + uncertainty if sustained is not None else None
    # Total independently reported arc length through the end of observation
    # includes residual drift, roll and reverse travel after the first stop.
    path = windows[-1]["travel_m"] - before["travel_m"]
    if cfg["max_stop_ms"] is not None and any(
        v > cfg["max_stop_ms"] for v in (*off.values(), interval) if v is not None
    ):
        issues.append("time_margin")
    if cfg["max_path_m"] is not None and path > cfg["max_path_m"]:
        issues.append("distance_margin")
    return dict(
        scope=cfg["source"],
        case=cfg["case"],
        mode=cfg["mode"],
        approval=False,
        trace_sha256=digest(raw),
        profile_sha256=digest(profile),
        samples=len(data),
        worst_gap_ms=gap,
        last_pretrigger_ms=t0,
        trigger_observed_ms=windows[0]["ms"],
        upper_off_ms=off,
        observed_rest_upper_ms=interval,
        observed_arc_m=path,
        flags=sorted(set(issues)),
    )


def fixture(fault="none"):
    if fault not in (
        "none",
        "held_rail",
        "restart",
        "rolling",
        "arm",
        "gap",
        "limits",
        "support",
        "early_end",
    ):
        raise ValueError("fault")
    cfg = dict(
        schema="stop-v1",
        mode="cut",
        source="generated",
        epoch=1,
        case="virtual-trace",
        review="illustration",
        rails=["main", "aux"],
        clock_error_ms=1,
        max_gap_ms=10,
        rest_ms=250,
        speed_threshold_mps=0.01,
        tip_threshold_mps=0.008,
        max_stop_ms=300,
        max_path_m=0.12,
        input_meter="switch",
        output_meter="output",
        motion_meter="independent-motion",
    )
    if fault == "limits":
        cfg.update(max_stop_ms=None, max_path_m=None, review=None)
    stream = io.StringIO()
    w = csv.writer(stream, lineterminator="\n")
    w.writerow((*FIELDS, "powered_main", "powered_aux"))
    path = 0.0
    for ms in range(0, 850 if fault == "early_end" else 1501, 10):
        if fault == "gap" and ms == 170:
            continue
        restart = fault == "restart" and ms >= 1040
        moving = 0.36 * max(0.0, min(1.0, (340 - ms) / 190))
        if fault == "rolling" and ms > 900:
            moving = -0.22
        tip = 0.05 if ms < 260 or fault == "arm" else 0.0
        path += abs(moving) * 0.01
        w.writerow(
            [
                ms,
                int(100 <= ms < 780),
                int(ms < 120 or restart),
                int(ms < 140 or restart),
                int(ms < 150),
                int(fault != "support"),
                round(path, 6),
                round(moving, 6),
                tip,
                int(ms < 160),
                int(ms < 180 or fault == "held_rail"),
            ]
        )
    return stream.getvalue().encode(), canonical(cfg) + b"\n"
