"""Open survey references after verifying all camera outputs on a split."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from rover_replay.records import digest
from .. import audit
from ..trails import measure, record, timing
from . import capture, faults, reader

DISTANCES = (1, 5, 10, 25)
TOLERANCE_M = 0.1


def distance_panel(gps, chains, length):
    truth, estimated = measure.lengths(gps, chains, float(length))
    errors = {name: np.abs(value - truth) for name, value in estimated.items()}
    valid = {name: np.isfinite(error) for name, error in errors.items()}
    good = {name: error <= TOLERANCE_M for name, error in errors.items()}
    common = np.logical_and.reduce(list(valid.values()))
    pair = valid["raw"] & valid["adaptive"]
    comparisons = {}
    for name, loss in errors.items():
        matched = valid[name] & valid["adaptive"]
        delta = errors["adaptive"][matched] - loss[matched]
        comparisons[name] = dict(
            supported=int(valid[name].sum()),
            success=int(good[name].sum()),
            all_possible_fraction=float(good[name].mean()) if len(truth) else None,
            supported_m=audit.stats(loss[valid[name]]),
            common_m=audit.stats(loss[common]),
            raw_adaptive_m=audit.stats(loss[pair])
            if name in ("raw", "adaptive")
            else None,
            matched_with_adaptive_m=audit.stats(loss[matched]),
            adaptive_matched_m=audit.stats(errors["adaptive"][matched]),
            improved_on_matched=int((delta < 0).sum()),
            worse_on_matched=int((delta > 0).sum()),
            newly_good=int((good["adaptive"] & ~good[name]).sum()),
            no_longer_good=int((good[name] & ~good["adaptive"]).sum()),
        )
    return dict(
        possible=len(truth),
        common=int(common.sum()),
        paired=int(pair.sum()),
        readers=comparisons,
    )


def condition(records, initial, gps):
    rows = {name: info["observations"] for name, info in records.items()}
    chains = {name: measure.Chain.from_rows(v) for name, v in rows.items()}
    steps = np.linalg.norm(np.diff(gps, axis=0), axis=1)
    errors = {}
    for name, chain in chains.items():
        value = np.linalg.norm(np.diff(chain.xyz, axis=0), axis=1)
        errors[name] = np.where(
            np.diff(chain.segments) == 0, abs(value - steps), np.nan
        )
    launch = int(
        np.logical_and.reduce([c.segments == 0 for c in chains.values()]).sum()
    )
    prefix = {}
    for name, chain in chains.items():
        offset = chain.xyz[launch - 1] @ initial.T - gps[launch - 1]
        prefix[name] = dict(
            horizontal_m=float(np.linalg.norm(offset[:2])),
            spatial_m=float(np.linalg.norm(offset)),
        )
    readers = {}
    for name, r in rows.items():
        metrics = measure.metrics(r, initial, gps, 1.0)
        overview = measure.overview(r)
        ok = np.isfinite(errors[name])
        raw = np.isfinite(errors["raw"])
        readers[name] = dict(
            states=dict(Counter(records[name]["states"])),
            accepted=metrics["accepted"],
            rejected=metrics["rejected"],
            lost_from_raw=int((raw & ~ok).sum()),
            gained_over_raw=int((ok & ~raw).sum()),
            longest=overview["longest_chain"],
            attempts=overview["attempts"],
            replaced=overview["substituted"],
            tracks=overview["tracks"]["tracks"],
            landmarks=overview["tracks"]["landmarks"],
            launch_intervals=metrics["prefix_pairs"] - 1,
            launch_m=metrics["prefix_m"],
            complete=metrics["continuous"],
            launch_error_m=metrics["prefix_end_error_m"],
            launch_horizontal_m=metrics["prefix_end_horizontal_m"],
            step_m=metrics["absolute_step_length_error_m"],
            step_over_200mm=int((errors[name] > 0.2).sum()),
            step_over_1m=int((errors[name] > 1).sum()),
            new_over_1m=int(((errors[name] > 1) & ~(errors["raw"] > 1)).sum()),
        )
    return dict(
        intervals=len(steps),
        travel_m=float(steps.sum()),
        readers=readers,
        common_prefix=dict(
            intervals=launch - 1,
            travel_m=float(steps[: launch - 1].sum()),
            error=prefix,
        ),
        windows={str(d): distance_panel(gps, chains, d) for d in DISTANCES},
    )


def nominal_gates(original):
    metrics = original["readers"]
    available = metrics["raw"]["complete"] and metrics["adaptive"]["complete"]
    base = metrics["raw"]["launch_horizontal_m"]
    limits = dict(
        coverage=metrics["adaptive"]["lost_from_raw"] == 0,
        horizontal=available
        and metrics["adaptive"]["launch_horizontal_m"] <= base + max(0.25, 0.05 * base),
    )
    for distance, statistic, tolerance in (
        ("10", "median", 0.002),
        ("10", "p95", 0.002),
        ("25", "p95", 0.010),
    ):
        window = original["windows"][distance]["readers"]
        a, b = (window[name]["supported_m"] for name in ("raw", "adaptive"))
        limits[f"{distance}m_{statistic}"] = bool(
            a and b and b[statistic] <= a[statistic] + tolerance
        )
    return limits


def section_gates(views):
    clean = nominal_gates(views["original"])
    rates = {v: views[v]["windows"]["10"]["readers"] for v in faults.VIEWS[1:]}
    # Window counts match across views within a section. Integer arithmetic
    # keeps exact percentage-point boundaries at the intended side.
    sizes = {views[v]["windows"]["10"]["possible"] for v in faults.VIEWS[1:]}
    if len(sizes) != 1 or min(sizes) <= 0:
        raise ValueError("missing paired windows")
    n = min(sizes)
    counts = {
        m: sum(values[m]["success"] for values in rates.values())
        for m in reader.METHODS
    }
    candidate = counts["adaptive"]
    gates = dict(
        **clean,
        improve_raw=candidate > counts["raw"],
        improve_uniform=candidate > counts["uniform"],
        clahe_tolerance=100 * (candidate - counts["clahe"]) >= -n * len(rates),
        individual_tolerance=all(
            100 * (values["adaptive"]["success"] - values["raw"]["success"]) >= -2 * n
            for values in rates.values()
        ),
        no_new_metre_errors=all(
            views[v]["readers"]["adaptive"]["new_over_1m"] == 0 for v in faults.VIEWS
        ),
    )
    return dict(
        criteria=gates,
        successes=counts,
        possible=n * len(rates),
        passed=all(gates.values()),
    )


def check_gaps(records):
    # No survey reader for the routes reserved for discontinuity checks.
    summary = {}
    for section in faults.CHECK:
        source = records[section, "original", "raw"]["observations"][1:]
        target = records[section, "original", "adaptive"]["observations"][1:]
        expected = [r["reason"] == "capture_gap" for r in source]
        measured = [r["reason"] == "capture_gap" for r in target]
        summary[str(section)] = dict(
            intervals=len(source),
            expected=sum(expected),
            measured=sum(measured),
            raw_lost=dict(Counter(r["reason"] for r in source if not r["accepted"])),
            adaptive_lost=dict(
                Counter(r["reason"] for r in target if not r["accepted"])
            ),
            extra_losses=sum(
                a["accepted"] and not b["accepted"]
                for a, b in zip(source, target, strict=True)
            ),
            passed=any(expected)
            and expected == measured
            and all(
                not r["accepted"]
                for r, gap in zip(target, expected, strict=True)
                if gap
            ),
        )
    return summary


def run(root, references, folder, split, *, verify=False):
    timing.preflight()
    data, source = capture.inspect_split(root, references, folder, split)
    sources = {split: source}
    answer = {}
    if split in ("eval", "check"):
        if split == "check":
            checks = data
        else:
            checks, sources["check"] = capture.inspect_split(
                root, references, folder, "check"
            )
        answer["gaps"] = check_gaps(checks)
    if split != "check":
        sections = {}
        for section in capture.SPLITS[split]:
            initial, gps = record.route(section).reference(root)
            views = {}
            for view in faults.VIEWS:
                records = {m: data[section, view, m] for m in reader.METHODS}
                views[view] = condition(records, initial, gps)
            sections[str(section)] = dict(views=views, outcome=section_gates(views))
        answer["sections"] = sections
        if split == "eval":
            answer["advance_in_research"] = all(
                r["outcome"]["passed"] for r in sections.values()
            ) and all(r["passed"] for r in answer["gaps"].values())
    result = dict(
        format="radiometry-audit-1",
        sources=sources,
        scoring=digest(Path(__file__).read_bytes()),
        survey=digest(Path(measure.__file__).read_bytes()),
        metrics=digest(Path(audit.__file__).read_bytes()),
        **answer,
    )
    return capture.write(folder / f"{split}-summary.json", result, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    capture.arguments(p)
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
