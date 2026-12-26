"""Score frozen models at bounded side views anchored to estimated source poses."""

from argparse import ArgumentParser
from pathlib import Path
import math

import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_odometry import motion

from ... import quarry, quality
from ...cpu import predict
from .. import scan
from . import METHODS, compare, diagnose, fit, survey

TEST = (4813, 4831, 4847, 4871, 4889, 4903)
ANCHORS = (16, 48)
CONTROLS = ("frames", "path")
ADDITIONS = ("mean", "minimum")
ALL = METHODS + ADDITIONS


def requests(measured):
    """Only the source trajectory estimated from the measured stereo is available."""
    for i in ANCHORS:
        for side in (-1, 1):
            c, s = math.cos(0.58), side * math.sin(0.58)
            mount = motion.transform(
                np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), [side * 0.5, 0, 0]
            )
            yield i, side, mount, motion.invert(mount) @ measured[i]


def combine(scores):
    first, second = (scores[k] for k in CONTROLS)
    values = dict(mean=0.5 * (first + second), minimum=np.minimum(first, second))
    return values, {key: compare.budgets(score) for key, score in values.items()}


def score(result, extra, truth, unseen):
    """The new combinations use identical predictions and quotas."""
    base = compare.measure(result, truth, unseen)
    scores, masks = extra
    ids = result.scene.indices
    target = truth.ravel()[ids]
    hidden = unseen.ravel()[ids]
    near = target >= compare.FB / 2
    good = quality.good(result.scene.estimates["robust"], target)
    for name in ADDITIONS:
        totals = dict(squared=float(np.square(scores[name] - good).sum(dtype=float)))
        for level, mask in masks[name].items():
            if (
                int(mask.sum()) != base["rankings"]["path"][level]["kept"]
                and level != "t95"
            ):
                raise ValueError("different transfer quota")
            totals[level] = dict(
                kept=int(mask.sum()),
                wrong=int((mask & ~good).sum()),
                sky=int((mask & (target <= 0)).sum()),
                unseen_kept=int((mask & hidden).sum()),
                unseen_wrong=int((mask & hidden & ~good).sum()),
                near_kept=int((mask & near).sum()),
                near_good=int((mask & near & good).sum()),
            )
        base["rankings"][name] = totals
    return base


def summarize(rows):
    base = compare.summarize(rows)
    for name in ALL:
        group = [row["rankings"][name] for row in rows]
        item = dict(
            brier=compare.ratio(sum(r["squared"] for r in group), base["candidates"])
        )
        for level in compare.BUDGETS:
            counts = {
                k: sum(r[level][k] for r in group)
                for k in (
                    "kept",
                    "wrong",
                    "sky",
                    "unseen_kept",
                    "unseen_wrong",
                    "near_kept",
                    "near_good",
                )
            }
            item[level] = dict(
                **counts,
                coverage=compare.ratio(counts["kept"], base["candidates"]),
                failure=compare.ratio(counts["wrong"], counts["kept"]),
                unseen_false_fraction=compare.ratio(
                    counts["unseen_wrong"], base["unseen"]
                ),
                close_recall=compare.ratio(counts["near_good"], base["all_near"]),
            )
        if name in METHODS and item != base["rankings"][name]:
            raise ValueError("different transfer summary")
        base["rankings"][name] = item
    return base


def decide(sites):
    if set(sites) != set(TEST):
        raise ValueError("incomplete camera transfer")
    if not all(item["candidates"] and item["finite"] for item in sites.values()):
        return dict(prefer_mean=False, reason="missing transfer cameras")

    def mean(*path):
        values = []
        for row in sites.values():
            for key in path:
                row = row[key]
            if row is None:
                return None
            values.append(row)
        return float(np.mean(values))

    rankings = {
        k: dict(
            brier=mean("rankings", k, "brier"),
            **{
                level: {
                    metric: mean("rankings", k, level, metric)
                    for metric in (
                        "coverage",
                        "failure",
                        "unseen_false_fraction",
                        "close_recall",
                    )
                }
                for level in compare.BUDGETS
            },
        )
        for k in ALL
    }
    depth = {
        k: {
            metric: mean("depth", k, metric)
            for metric in ("pixels", "cm", "over5cm", "failure", "near_failure")
        }
        for k in compare.DEPTHS
    }
    wins = {
        k: sum(
            row["rankings"]["mean"]["p30"]["failure"]
            < row["rankings"][k]["p30"]["failure"]
            for row in sites.values()
        )
        for k in CONTROLS
    }
    checks = dict(
        rank=all(
            rankings["mean"]["p30"]["failure"] < rankings[k]["p30"]["failure"]
            for k in CONTROLS
        ),
        sites=min(wins.values()) >= 4,
        wider=all(
            rankings["mean"]["p70"]["failure"] <= rankings[k]["p70"]["failure"]
            for k in CONTROLS
        ),
        calibration=all(
            rankings["mean"]["brier"] <= rankings[k]["brier"] for k in CONTROLS
        ),
    )
    return dict(
        prefer_mean=all(checks.values()),
        checks=checks,
        wins=wins,
        rankings=rankings,
        depth=depth,
    )


def evaluate(seed, previous, depth, models):
    if seed not in TEST:
        raise ValueError("unexpected camera transfer seed")
    rows, times, empty = [], [], []
    failed = None
    try:
        scene, ref = survey.reconstruct(seed, previous["prior"], labels=True)
    except motion.Lost as error:
        failed = str(error)
    if failed is None:
        field = quarry.terrain(seed)
        for index, side, mount, pose in requests(scene.measured_from_map):
            start = predict.timestamp()
            result = compare.forecast(scene, pose, previous, depth, models)
            if result is None:
                empty.append([index, side])
                continue
            ready = predict.timestamp()
            extra = combine(result.scores)
            done = predict.timestamp()
            # Only now reveal the reference camera anchor, exposures and surfaces.
            target = ref.poses[index] @ mount
            _, truth = quarry.picture(field, quarry.CAMERA, target)
            unseen = scan.unseen(truth, ref, target)
            measured = score(result, extra, truth, unseen)
            offset = pose @ motion.invert(ref.poses[0]) @ target
            drift = float(np.linalg.norm(offset[:3, 3]))
            angle = math.degrees(
                math.acos(np.clip((np.trace(offset[:3, :3]) - 1) * 0.5, -1, 1))
            )
            rows.append(
                dict(
                    index=index,
                    side=side,
                    drift_m=drift,
                    rotation_deg=angle,
                    camera=diagnose.reference(truth),
                    **measured,
                )
            )
            times.append(
                dict(
                    index=index,
                    side=side,
                    extra=predict.duration(ready, done),
                    total=predict.duration(start, done),
                )
            )
            del result, extra
    return dict(
        seed=seed,
        failed_map=failed,
        no_candidates=empty,
        queries=rows,
        summary=summarize(rows),
    ), times


def source(study):
    held = compare.validate(study)
    here = Path(__file__).parent
    return dict(
        held=digest(canonical(held)),
        model=held["model"],
        code={
            name: digest((here / name).read_bytes())
            for name in ("transfer.py", "TRANSFER.md", "diagnose.py")
        },
    )


def validate(study):
    root = study / "visibility"
    raw = (root / "transfer.json").read_bytes()
    report = parse(raw)
    timing = parse((root / "transfer-time.json").read_bytes())
    if (
        raw != canonical(report)
        or report["source"] != source(study)
        or digest(raw) != timing["measurements"]
        or [item["seed"] for item in report["sites"]] != list(TEST)
        or [item["seed"] for item in timing["sites"]] != list(TEST)
    ):
        raise ValueError("inconsistent transfer source")
    summaries = {}
    rows = []
    for item, t in zip(report["sites"], timing["sites"], strict=True):
        ids = [[q["index"], q["side"]] for q in item["queries"]]
        expected = (
            []
            if item["failed_map"] is not None
            else [[i, s] for i in ANCHORS for s in (-1, 1)]
        )
        if (
            sorted(ids + item["no_candidates"]) != expected
            or ids != [[q["index"], q["side"]] for q in t["queries"]]
            or item["summary"] != summarize(item["queries"])
        ):
            raise ValueError("different transfer queries")
        summaries[item["seed"]] = item["summary"]
        rows.extend(item["queries"])
    if decide(summaries) != report["decision"] or summarize(rows) != report["pooled"]:
        raise ValueError("inconsistent transfer decision")
    return report


def run(study):
    identity = source(study)
    previous, depth, models, _ = fit.load(study)
    folder = study / "visibility"
    records, times = [], []
    for seed in TEST:
        item, t = evaluate(seed, previous, depth, models)
        records.append(item)
        times.append(dict(seed=seed, queries=t))
        scores = item["summary"]["rankings"]
        print(
            "site",
            seed,
            len(t),
            item["summary"]["candidates"],
            {k: scores[k]["p30"]["failure"] for k in CONTROLS + ADDITIONS},
            flush=True,
        )
    chosen = decide({item["seed"]: item["summary"] for item in records})
    pooled = summarize([row for item in records for row in item["queries"]])
    raw = canonical(
        dict(source=identity, sites=records, decision=chosen, pooled=pooled)
    )
    seal(folder / "transfer.json", raw)
    seal(
        folder / "transfer-time.json",
        canonical(dict(measurements=digest(raw), sites=times)),
    )
    print(
        {k: v for k, v in chosen.items() if k not in ("depth", "rankings")}, flush=True
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument(
        "--verify", action="store_true", help="check existing measurement only"
    )
    args = parser.parse_args()
    if not args.verify:
        run(args.study)
    print("verified", digest(canonical(validate(args.study))))


if __name__ == "__main__":
    main()
