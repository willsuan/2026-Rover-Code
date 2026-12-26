"""Select on development motion shape and compare each retained condition."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rover_replay.records import digest, parse
from ..centres import metrics, study as previous
from ..distant import study as earlier
from ..exposure_transfer import capture as archive, faults
from ..trails import record, timing
from . import capture, stream


def choose(scores):
    if set(scores) != {f"{n:02d}-{v}" for n, v, _ in previous.cases("dev")}:
        raise ValueError("incomplete light development")
    costs = {}
    for name in ("stock", "joint", *stream.METHODS):
        clean = [scores[f"{n:02d}-original"][name] for n in (22, 8, 21)]
        altered = [scores["22-" + v][name] for v in faults.VIEWS[1:]]
        if not np.all(np.isfinite(clean + altered)) or min(clean + altered) < 0:
            raise ValueError("invalid shape score")
        a, b = float(np.mean(clean)), float(np.mean(altered))
        costs[name] = dict(original=a, disturbed=b, total=0.5 * (a + b))
    best = min(stream.METHODS, key=lambda x: costs[x]["total"])
    old, new = costs["joint"], costs[best]
    return dict(
        primary=best,
        costs=costs,
        qualified=(
            new["total"] <= 0.95 * old["total"]
            and new["disturbed"] <= 0.90 * old["disturbed"]
            and new["original"] <= 1.10 * old["original"]
        ),
    )


def frozen(folder, selection):
    capture.choices(folder, "eval", selection)
    data = parse((folder / "choice.json").read_bytes())
    if (
        data["program"] != digest(Path(__file__).read_bytes())
        or choose(data["scores"]) != data["decision"]
    ):
        raise ValueError("different selection or evaluator")
    return data["decision"]


def criteria(views):
    # Retain the same sensor coverage and chord gates. Replace only angular
    # and horizontal targets as specified for this stronger camera baseline.
    original = metrics.criteria(views)["checks"]
    keep = (
        "complete",
        "support",
        "no_new_metre_errors",
        "chord_10_median",
        "chord_10_p95",
        "chord_25_p95",
        "ten_m_success",
    )
    checks = {k: original.get(k, False) for k in keep}
    if checks["complete"]:
        for field, get in (
            ("rms", lambda v, k: v["prefix"][k]["rms_horizontal_m"]),
            ("end", lambda v, k: v["prefix"][k]["end_horizontal_m"]),
            ("bearing", lambda v, k: v["bearing"]["absolute_deg"][k]["p95"]),
        ):
            a, b = (
                np.asarray([get(views[x], k) for x in faults.VIEWS])
                for k in ("stock", "test")
            )
            checks[field + "_guard"] = bool(np.all(b <= a + np.maximum(0.10, 0.10 * a)))
            if field != "end":
                checks[field + "_glare"] = bool(b[1] <= 0.80 * a[1])
                checks[field + "_disturbed"] = bool(
                    np.mean(b[1:]) <= 0.80 * np.mean(a[1:])
                )
    return dict(passed=all(checks.values()), checks=checks)


def assess(variants, initial, gps, factor):
    scores, angles = earlier.shape(gps, variants)
    comparisons = {}
    for name, steps in variants.items():
        if name == "joint":
            continue
        scales = {"factory": 1.0}
        if factor is not None:
            scales["scaled"] = factor
        comparisons[name] = {
            k: metrics.measurements(
                dict(stock=variants["joint"], test=steps),
                initial,
                gps,
                dict(stock=v, test=v),
            )
            for k, v in scales.items()
        }
    return dict(loss=scores, angles=angles, comparisons=comparisons)


def score(
    root, prior, bearings, folder, split, *, choice, selection=None, verify=False
):
    if split == "eval":
        decision = frozen(folder, selection)
    observations, key = capture.gather(
        root, prior, bearings, folder, split, choice=choice, selection=selection
    )
    baseline = earlier.frozen(bearings, choice)
    scale = baseline["factor"] if split == "eval" else None
    old = parse((bearings / f"{split}-report.json").read_bytes())
    header = parse((folder / f"{split}.json").read_bytes())
    if old["forecasts"] != header["context"]["previous"]:
        raise ValueError("different historical measurements")
    # The evaluator verifies all camera forecasts before opening either survey.
    outcomes = {}
    scores = {}
    checks = {}
    for n, view in observations:
        if view != "original":
            continue
        initial, gps = record.route(n).reference(root)
        table = {}
        for (number, v), (methods, _) in observations.items():
            if number != n:
                continue
            row = assess(methods, initial, gps, scale)
            before = old["results"][str(n)][v]
            if any(row["loss"][k] != before["scores"][k] for k in ("joint", "stock")):
                raise ValueError("changed prior shape control")
            for k, comparison in row["comparisons"]["stock"].items():
                control = before["metrics"]["joint"][k]
                if any(
                    comparison["prefix"][a] != control["prefix"][b]
                    for a, b in (("stock", "test"), ("test", "stock"))
                ):
                    raise ValueError("control paths differ")
            scores[f"{n:02d}-{v}"] = row["loss"]
            table[v] = row
        outcomes[str(n)] = table
        if split == "eval":
            checks[str(n)] = criteria(
                {
                    v: row["comparisons"][decision["primary"]]["factory"]
                    for v, row in table.items()
                }
            )
    if split == "dev":
        decision = choose(scores)
        selection = archive.write(
            folder / "choice.json",
            dict(
                format="light-choice-1",
                capture=capture.sources(),
                program=digest(Path(__file__).read_bytes()),
                forecasts=key,
                scores=scores,
                decision=decision,
            ),
            verify,
        )
        print("selection", selection)
    report = dict(
        format="light-score-1",
        split=split,
        selection=selection,
        forecasts=key,
        results=outcomes,
        decision=decision,
        checks=checks,
    )
    return archive.write(folder / f"{split}-report.json", report, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    capture.arguments(p)
    timing.preflight()
    print(score(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
