"""Compare two sealed sets of camera displacements without refitting a trajectory."""

from __future__ import annotations

from collections import Counter

import numpy as np

from .. import audit
from ..exposure_transfer import faults
from ..trails import drift, measure


def scaled(chain, factor):
    if not np.isfinite(factor) or not 0.8 <= factor <= 1.2:
        raise ValueError("unexpected scale")
    return measure.Chain(chain.xyz * factor, chain.segments)


def measurements(rows, initial, gps, factors):
    """Return paired bearing, bend, length, continuity and absolute prefix metrics."""
    if set(rows) != {"stock", "test"} or rows.keys() != factors.keys():
        raise ValueError("need exactly two methods and their scales")
    if (
        len(gps) < 2
        or gps.shape != (len(gps), 3)
        or initial.shape != (3, 3)
        or not np.isfinite(gps).all()
        or not np.isfinite(initial).all()
        or np.any(gps[0] != 0)
    ):
        raise ValueError("invalid reference")
    clock = [(r["frame"], r["stamp_us"]) for r in rows["stock"]]
    gaps = [r["reason"] == "capture_gap" for r in rows["stock"]]
    for data in rows.values():
        if (
            len(data) != len(gps)
            or [(r["frame"], r["stamp_us"]) for r in data] != clock
            or [r["reason"] == "capture_gap" for r in data] != gaps
            or data[0]["accepted"]
        ):
            raise ValueError("misaligned camera histories")
    chains = {
        k: scaled(measure.Chain.from_rows(v), factors[k]) for k, v in rows.items()
    }
    step = np.linalg.norm(np.diff(gps, axis=0), axis=1)
    travel = np.r_[0.0, step.cumsum()]
    length = int(
        np.logical_and.reduce([v.segments == 0 for v in chains.values()]).sum()
    )
    steps = {}
    prefix = {}
    for name, chain in chains.items():
        if not np.isfinite(chain.xyz).all():
            raise ValueError("invalid estimate")
        diff = np.linalg.norm(np.diff(chain.xyz, axis=0), axis=1) - step
        steps[name] = np.where(np.diff(chain.segments) == 0, abs(diff), np.nan)
        error = chain.xyz[:length] @ initial.T - gps[:length]
        horizontal = np.linalg.norm(error[:, :2], axis=1)
        spatial = np.linalg.norm(error, axis=1)
        prefix[name] = dict(
            end_horizontal_m=float(horizontal[-1]),
            end_spatial_m=float(spatial[-1]),
            rms_horizontal_m=float(np.sqrt(np.mean(horizontal**2))),
            rms_spatial_m=float(np.sqrt(np.mean(spatial**2))),
        )
    methods = {}
    for name, err in steps.items():
        ok = np.isfinite(err)
        methods[name] = dict(
            accepted=int(ok.sum()),
            rejected=dict(
                Counter(r["reason"] for r in rows[name][1:] if not r["accepted"])
            ),
            lost=int((np.isfinite(steps["stock"]) & ~ok).sum()),
            recovered=int((~np.isfinite(steps["stock"]) & ok).sum()),
            over_200mm=int((err > 0.2).sum()),
            over_1m=int((err > 1).sum()),
            new_over_1m=int(((err > 1) & ~(steps["stock"] > 1)).sum()),
            absolute_step_m=audit.stats(err[ok]),
        )
    windows = {}
    for distance in (10, 25):
        truth, pred = measure.lengths(gps, chains, distance)
        pair = np.isfinite(pred["stock"]) & np.isfinite(pred["test"])
        stats = {}
        for name, value in pred.items():
            err = value - truth
            ok = np.isfinite(err)
            stats[name] = dict(
                connected=int(ok.sum()),
                success=int((abs(err) <= 0.1).sum()),
                supported_m=audit.stats(abs(err[ok])),
                signed_median_m=float(np.median(err[ok])) if ok.any() else None,
                paired_m=audit.stats(abs(err[pair])),
            )
        windows[str(distance)] = dict(
            possible=len(truth), paired=int(pair.sum()), **stats
        )
    return dict(
        intervals=len(step),
        travel_m=float(travel[-1]),
        steps=methods,
        prefix=dict(
            intervals=length - 1,
            travel_m=float(travel[length - 1]),
            complete=length == len(gps),
            **prefix,
        ),
        bearing=drift.direction(travel, gps, chains, initial, 10),
        bend=drift.bends(travel, gps, chains, 10),
        windows=windows,
    )


def criteria(views):
    """Original calibration only. An unavailable paired comparison cannot pass."""
    if set(views) != set(faults.VIEWS):
        raise ValueError("incomplete comparison")
    if len({v["windows"]["10"]["possible"] for v in views.values()}) != 1:
        raise ValueError("changed reference windows")
    complete = all(
        v["prefix"]["complete"]
        and v["bearing"]["paired"] > 0
        and all(w["paired"] > 0 for w in v["windows"].values())
        for v in views.values()
    )
    checks = dict(
        complete=complete,
        support=all(v["steps"]["test"]["lost"] == 0 for v in views.values()),
        no_new_metre_errors=all(
            v["steps"]["test"]["new_over_1m"] == 0 for v in views.values()
        ),
    )
    if not complete:
        return dict(passed=False, checks=checks)
    for key, extract in (
        ("rms", lambda v, k: v["prefix"][k]["rms_horizontal_m"]),
        ("bearing", lambda v, k: v["bearing"]["absolute_deg"][k]["p95"]),
        ("terminal", lambda v, k: v["prefix"][k]["end_horizontal_m"]),
    ):
        stock, test = (
            np.array([extract(views[x], k) for x in faults.VIEWS])
            for k in ("stock", "test")
        )
        checks[key + "_tolerance"] = bool(np.all(test <= stock * 1.05))
        if key != "terminal":
            checks[key + "_original"] = bool(test[0] <= stock[0] * 0.85)
            checks[key + "_disturbed"] = bool(
                test[1:].mean() <= stock[1:].mean() * 0.85
            )
    for distance, item, budget in (
        ("10", "median", 0.002),
        ("10", "p95", 0.002),
        ("25", "p95", 0.010),
    ):
        checks[f"chord_{distance}_{item}"] = all(
            w["test"]["paired_m"][item] <= w["stock"]["paired_m"][item] + budget
            for v in views.values()
            for w in [v["windows"][distance]]
        )
    checks["ten_m_success"] = all(
        100 * (w["stock"]["success"] - w["test"]["success"]) <= 2 * w["possible"]
        for v in views.values()
        for w in [v["windows"]["10"]]
    )
    return dict(passed=all(checks.values()), checks=checks)
