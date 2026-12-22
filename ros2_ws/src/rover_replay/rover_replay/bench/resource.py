"""Read-only resource screens. Never authorizes deployment or electrical loads."""

from __future__ import annotations

import csv
import io
import math
import numpy as np
from ..records import canonical, digest, finite, identifier, natural, parse
from .energy import PowerTrace, time_quantile

FIELDS = (
    "ms",
    "gpu_pct",
    "memory_available_mib",
    "memory_total_mib",
    "temp_c",
    "throttled",
    "oom",
    "hard_misses",
    "captured",
    "recorded",
    "dropped",
    "input_v",
    "input_a",
)


def _budget(data):
    d = parse(data)
    if (
        set(d)
        != {
            "schema",
            "source",
            "run",
            "review",
            "sensor",
            "energy_wh",
            "max_gap_ms",
            "windows",
        }
        or d["schema"] != "load-v1"
    ):
        raise ValueError("budget_schema")
    if d["source"] not in ("generated", "recording"):
        raise ValueError("source")
    for name in ("run", "sensor"):
        identifier(d[name])
    if d["review"] is not None:
        identifier(d["review"])
    natural(d["max_gap_ms"], 1, 5000)
    if d["energy_wh"] is not None and (
        not finite(d["energy_wh"]) or d["energy_wh"] <= 0
    ):
        raise ValueError("energy_rating")
    windows = d["windows"]
    if not isinstance(windows, list) or len(windows) > 20:
        raise ValueError("window_count")
    seen = set()
    for w in windows:
        if (
            set(w) != {"duration_ms", "limit_w"}
            or not finite(w["limit_w"])
            or w["limit_w"] <= 0
        ):
            raise ValueError("rating")
        ms = natural(w["duration_ms"], 1)
        if ms in seen:
            raise ValueError("duplicate_window")
        seen.add(ms)
    return d


def analyze(raw, budget):
    d = _budget(budget)
    reader = csv.reader(io.StringIO(raw.decode("utf8")), strict=True)
    header = tuple(next(reader, ()))
    cores = tuple(f"cpu{i}_pct" for i in range(len(header) - len(FIELDS)))
    if not 1 <= len(cores) <= 256 or header != FIELDS + cores:
        raise ValueError("load_columns")
    rows = []
    for row in reader:
        if len(row) != len(header):
            raise ValueError("row_length")
        rows.append(tuple(map(float, row)))
    a = np.asarray(rows, dtype=float)
    if len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("invalid_samples")
    z = dict(zip(header, a.T))
    t = z["ms"]
    counts = a[:, 5:11]
    if (
        np.any(t != np.floor(t))
        or t[0] < 0
        or t[-1] >= 2**53
        or np.any(np.diff(t) <= 0)
        or np.any(counts < 0)
        or np.any(counts != np.floor(counts))
        or np.any(counts >= 2**53)
        or np.any(counts[:, 0] > 1)
        or np.any(np.diff(counts[:, 1:], axis=0) < 0)
        or np.any(a[:, 2] < 0)
        or np.any(a[:, 3] <= 0)
        or np.any(a[:, 2] > a[:, 3])
        or np.ptp(a[:, 3]) != 0
        or np.any(a[:, 11:13] < 0)
        or np.any(a[:, 1] < 0)
        or np.any(a[:, 1] > 100)
        or np.any(a[:, 13:] < 0)
        or np.any(a[:, 13:] > 100)
    ):
        raise ValueError("sample_range")
    flags = []
    elapsed = int(t[-1] - t[0])
    maximum_gap = int(np.diff(t).max())
    if not d["review"]:
        flags.append("unreviewed")
    if elapsed < 3600000:
        flags.append("shorter_than_hour")
    if maximum_gap > d["max_gap_ms"]:
        flags.append("sampling_gap")
    # Cumulative counters must be zero-based for the run. A backlog is
    # permitted during capture, never after the last row.
    pending = z["captured"] - z["recorded"] - z["dropped"]
    if pending.min() < 0 or pending[-1] != 0:
        flags.append("unaccounted_frames")
    if z["captured"][-1] == 0:
        flags.append("no_frames")
    for flag in ("throttled", "oom", "hard_misses", "dropped"):
        if z[flag].max() > 0:
            flags.append(flag)
    tails = {key: time_quantile(t, z[key], 0.95) for key in (*cores, "gpu_pct")}
    if any(tails[k] > 75.0 for k in cores):
        flags.append("cpu_p95")
    if tails["gpu_pct"] > 75.0:
        flags.append("gpu_p95")
    low = float(np.min(a[:, 2] / a[:, 3]))
    if low < 0.2:
        flags.append("memory")
    signal = PowerTrace((t - t[0]) * 0.001, a[:, 11] * a[:, 12])
    windows = []
    if not d["windows"]:
        flags.append("missing_ratings")
    for spec in d["windows"]:
        seconds = spec["duration_ms"] * 0.001
        if spec["duration_ms"] > elapsed or spec["duration_ms"] < maximum_gap:
            flags.append("unresolved_window")
            windows.append(dict(**spec, mean_w=None))
            continue
        peak = signal.peak(seconds)
        fraction = peak["mean_w"] / spec["limit_w"]
        windows.append(dict(**spec, **peak, fraction=fraction))
        if fraction > 0.8 + 1.0e-10:
            flags.append("window_margin")
    if d["energy_wh"] is None:
        flags.append("missing_capacity")
    elif d["energy_wh"] < 1.25 * signal.watt_hours:
        flags.append("energy_margin")
    return dict(
        scope=d["source"],
        run=d["run"],
        sensor=d["sensor"],
        review_reference=d["review"],
        trace_sha256=digest(raw),
        budget_sha256=digest(budget),
        samples=len(a),
        duration_ms=elapsed,
        max_gap_ms=maximum_gap,
        p95_pct=tails,
        min_free_fraction=low,
        peak_temp_c=float(z["temp_c"].max()),
        captured=int(z["captured"][-1]),
        dropped=int(z["dropped"][-1]),
        recorded=int(z["recorded"][-1]),
        hard_misses=int(z["hard_misses"][-1]),
        windows=windows,
        integrated_wh=signal.watt_hours,
        flags=sorted(set(flags)),
        approval=False,
    )


def fixture(fault="none", duration_ms=3600000):
    if fault not in ("none", "loss", "overload", "gap", "unknown"):
        raise ValueError("fault")
    natural(duration_ms, 500, 7200000)
    cfg = dict(
        schema="load-v1",
        source="generated",
        run="mock-load",
        sensor="virtual-inlet",
        review="fixture-limits",
        energy_wh=120.0,
        max_gap_ms=100,
        windows=[
            dict(duration_ms=500, limit_w=132.0),
            dict(duration_ms=60000, limit_w=105.0),
        ],
    )
    if fault == "unknown":
        cfg.update(review=None, energy_wh=None, windows=[])
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow((*FIELDS, "cpu0_pct", "cpu1_pct"))
    for ms in range(0, duration_ms + 1, 100):
        if fault == "gap" and ms == 300:
            continue
        captured = ms // 50
        spike = int(fault == "overload" and 300 <= ms <= 1400)
        current = 3.15 + 0.40 * math.sin(ms * 0.00012) + 2.0 * spike
        w.writerow(
            [
                ms,
                53,
                2200,
                8192,
                51 + 4 * spike,
                spike,
                0,
                int(fault == "loss" and ms > 100),
                captured,
                captured - int(fault == "loss" and ms >= 300),
                0,
                22.8,
                round(current, 5),
                64,
                45,
            ]
        )
    return out.getvalue().encode(), canonical(cfg) + b"\n"
