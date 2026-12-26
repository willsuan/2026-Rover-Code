"""Measure disjoint cart blocks, then separately check both previously scored routes."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_odometry import motion
from stereo_odometry.window.source import resolve
from study_io.opencv import serial
from .. import collect, evaluate, filter, memory
from ..cpu import predict
from . import CHECKS, METHODS, PRIMARY, engine, fit


def windows(route):
    if route.number in CHECKS:
        return [(route.first, route.last)]
    if route.number != PRIMARY:
        raise ValueError("unexpected cart section")
    # The exact windows of the separate transfer experiment and another
    # sixteen guard frames on each side are excluded, including map history.
    old = np.rint(np.linspace(route.first, route.last - 15, 12)).astype(int)
    return [(int(a + 32), int(b - 17)) for a, b in zip(old[:-1], old[1:], strict=True)]


def average(x):
    return float(np.mean(x, dtype=float))


def scores(result, right):
    """Compute full-canvas errors by adding each method's missing subset."""
    reference = result.base.image
    target = right.ravel()[result.indices]
    errors = {name: np.abs(value - target) for name, value in result.estimates.items()}
    visible = result.base.scale > 0
    observed = np.abs(reference - right)[visible]
    fixed = observed.sum(dtype=float)
    all_values = {
        name: float((fixed + e.sum(dtype=float)) / right.size)
        for name, e in errors.items()
    }
    if (
        abs(all_values["carry"] - average(np.abs(reference - right))) > 1e-8
        or abs(all_values["adaptive"] - average(np.abs(result.image - right))) > 1e-8
    ):
        raise ValueError("inconsistent completed image")
    half = np.log(10) * result.scale
    score = dict(
        all=all_values,
        coverage=average(visible),
        border_fraction=average(result.border),
        missing={name: average(e) for name, e in errors.items()},
        retained=evaluate.rank_error(errors["adaptive"], result.scale),
        interval=average(errors["adaptive"] <= half),
        half_width=average(half),
        inliers=result.base.step.pose.inliers,
    )
    for group, mask in (("border", result.border), ("hole", ~result.border)):
        if mask.any():
            score[group] = {name: average(e[mask]) for name, e in errors.items()}
    return score


def summarize(rows):
    trials = [r for r in rows if r["status"] in ("ok", "lost")]
    valid = [r for r in trials if r["status"] == "ok"]
    if not valid:
        raise ValueError("no accepted trials")

    def mean_methods(items, key):
        return {method: average([r[key][method] for r in items]) for method in METHODS}

    summary = dict(
        attempts=len(trials),
        refused=len(trials) - len(valid),
        gaps=sum(r["status"] == "gap" for r in rows),
        coverage=average([r["coverage"] for r in trials]),
        all=mean_methods(trials, "all"),
        missing=mean_methods(valid, "missing"),
    )
    for key in ("border_fraction", "retained", "interval", "half_width"):
        summary[key] = average([r[key] for r in valid])
    for key in ("border", "hole"):
        subset = [r for r in valid if key in r]
        if subset:
            summary[key] = mean_methods(subset, key)
    grouped = []
    for block in sorted({r["block"] for r in rows}):
        items = [r for r in trials if r["block"] == block]
        if not items:
            raise ValueError("no trials for evaluation block")
        grouped.append(dict(block=block, n=len(items), all=mean_methods(items, "all")))
    summary["blocks"] = grouped
    comparisons = {}
    for key in METHODS[:-1]:
        delta = np.array([r["all"][key] - r["all"]["adaptive"] for r in trials])
        worst = int(np.argmin(delta))
        comparisons[key] = dict(
            block_wins=sum(
                item["all"]["adaptive"] < item["all"][key] for item in grouped
            ),
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            mean=average(delta),
            worst=float(delta[worst]),
            worst_index=trials[worst]["index"],
        )
    summary["comparisons"] = comparisons
    return summary


def timings(data):
    return {
        key: {
            clock: np.percentile([r[key][clock] for r in data], [50, 95]).tolist()
            for clock in ("cpu_ms", "wall_ms")
        }
        for key in ("base", "proposal", "mixture", "completion", "update", "combined")
    }


def check_base(row, primary, native):
    if any(row[k] != primary[k] for k in ("index", "stamp_us", "status")):
        raise ValueError("changed camera schedule or tracking decision")
    if row["status"] == "lost" and row["reason"] != primary["reason"]:
        raise ValueError("changed refusal reason")
    if row["status"] == "ok" and (
        row["inliers"] != primary["inliers"]
        or row["coverage"] != primary["coverage"]
        or abs(row["all"]["carry"] - primary["all"]["temporal"])
        > (2e-5 if native else 1e-8)
    ):
        raise ValueError("primary result changed")


def replay(stream, blocks, base, models, primary=None, native=False):
    cv.setRNGSeed(collect.SEED)
    allowed = {
        i: k for k, (first, last) in enumerate(blocks) for i in range(first, last + 1)
    }
    rows = []
    data = []
    history = None
    previous = 0
    for index, stamp, pair in stream:
        if index not in allowed:
            history = None
            continue
        row = dict(index=index, stamp_us=stamp, block=allowed[index])
        result = None
        if history is None or stamp - previous > collect.GAP_US:
            row["status"] = "start" if history is None else "gap"
        else:
            try:
                result = engine.forecast(base, models, history, pair.left)
            except motion.Lost as error:
                value = average(cv.absdiff(history.pair.right, pair.right))
                row.update(
                    status="lost",
                    reason=str(error),
                    all=dict.fromkeys(METHODS, value),
                    coverage=0.0,
                )
            else:
                row.update(status="ok", **scores(result, pair.right))

        if primary is not None:
            check_base(row, primary[len(rows)], native)
        start = predict.timestamp()
        history = memory.update(pair, None if result is None else result.base.step)
        if result is not None:
            elapsed = result.elapsed
            elapsed["update"] = predict.duration(start, predict.timestamp())
            elapsed["combined"] = {
                clock: sum(elapsed[k][clock] for k in ("base", "completion", "update"))
                for clock in ("cpu_ms", "wall_ms")
            }
            data.append(dict(index=index, **elapsed))
        rows.append(row)
        previous = stamp
        if len(rows) % 200 == 0:
            print(len(rows), flush=True)
    if [row["index"] for row in rows] != list(allowed) or (
        primary is not None and len(primary) != len(rows)
    ):
        raise ValueError("incomplete appearance comparison")
    return rows, data


def decision(results):
    if set(results) != {PRIMARY, *CHECKS}:
        raise ValueError("missing completion route")
    first = results[PRIMARY]
    block_count = len(first["blocks"])
    criteria = dict(
        whole=all(first["all"]["adaptive"] < first["all"][key] for key in METHODS[:-1]),
        missing=all(
            first["missing"]["adaptive"] < first["missing"][key] for key in METHODS[:-1]
        ),
        blocks=all(
            first["comparisons"][key]["block_wins"] > block_count / 2
            for key in METHODS[:-1]
        ),
        prior_routes=all(
            results[k]["all"]["adaptive"] < results[k]["all"]["carry"] for k in CHECKS
        ),
    )
    return dict(criteria=criteria, prefer_adaptive=all(criteria.values()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "study",
        type=Path,
        help="parent study with model.json, completion and prior held results",
    )
    parser.add_argument("section", type=int, choices=(PRIMARY, *CHECKS))
    parser.add_argument("--accelerate", action="store_true")
    args = parser.parse_args()
    checks = serial()
    route = resolve(args.section)
    folder = args.study / "completion"
    package, parent = filter.load(args.study / "model.json")
    models, key = fit.load(folder, parent)
    base = (
        predict.Native(package["temporal"], accelerated=True)
        if args.accelerate
        else predict.Reference(package["temporal"])
    )
    record = dict(
        version=1,
        model=key,
        parent=parent,
        accelerated=args.accelerate,
        opencv=checks,
        code={
            name: digest((Path(__file__).parent / name).read_bytes())
            for name in ("engine.py", "compare.py")
        },
    )
    if args.accelerate:
        record["module"] = digest(Path(base.cpu.__file__).read_bytes())

    def read(section):
        raw = (folder / f"section{section}.json").read_bytes()
        saved = parse(raw)
        if (
            any(saved[k] != v for k, v in record.items())
            or saved["section"] != section
            or saved["archive"] != resolve(section).archive
            or saved["summary"] != summarize(saved["rows"])
        ):
            raise ValueError("changed comparison identity")
        return saved["summary"], digest(raw)

    primary = source = None
    if args.section in CHECKS:
        read(PRIMARY)
        raw = (args.study / f"held{args.section}" / "measurements.json").read_bytes()
        source = digest(raw)
        evidence = parse(raw)
        if evidence["model"] != parent or evidence["archive"] != route.archive:
            raise ValueError("primary camera identity")
        primary = evidence["rows"]
    rows, times = replay(
        route.frames(args.root), windows(route), base, models, primary, args.accelerate
    )
    summary = summarize(rows)
    raw = canonical(
        dict(
            **record,
            section=args.section,
            archive=route.archive,
            primary=source,
            rows=rows,
            summary=summary,
        )
    )
    seal(folder / f"section{args.section}.json", raw)
    seal(
        folder / f"section{args.section}-time.json",
        canonical(dict(measurements=digest(raw), times=times, summary=timings(times))),
    )
    print(summary["all"], summary["missing"], flush=True)
    if all((folder / f"section{s}.json").exists() for s in (PRIMARY, *CHECKS)):
        parts = {s: read(s) for s in (PRIMARY, *CHECKS)}
        result = decision({s: item[0] for s, item in parts.items()})
        seal(
            folder / "decision.json",
            canonical(
                dict(**result, model=key, measurements=[v[1] for v in parts.values()])
            ),
        )
        print(result)


if __name__ == "__main__":
    main()
