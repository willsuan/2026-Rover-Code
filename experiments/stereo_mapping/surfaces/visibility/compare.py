"""Evaluate fixed close surface estimates and freeze masks before rendering truth."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_odometry import motion

from ... import quality, quarry
from ...cpu import predict
from .. import scan
from ..consensus import queries
from . import DEPTHS, METHODS, TEST, evidence, fit, survey

FB = quarry.CAMERA.f_px * quarry.CAMERA.baseline_m
BUDGETS = ("p30", "p70", "t95")


@dataclass(frozen=True)
class Forecast:
    scene: evidence.Inspection
    scores: dict
    masks: dict
    elapsed: dict


def budgets(scores):
    n = len(scores)
    if (
        n == 0
        or scores.shape != (n,)
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
    ):
        raise ValueError("invalid visibility probability")
    # Same deterministic tie order for every method, independent of labels.
    order = np.lexsort((np.random.default_rng(881).permutation(n), -scores))
    rank = np.empty(n, np.int32)
    rank[order] = np.arange(n)
    return dict(
        p30=rank < max(1, int(0.30 * n)),
        p70=rank < max(1, int(0.70 * n)),
        t95=scores >= 0.95,
    )


def forecast(scene, pose, previous, depth, models):
    current = evidence.inspect(scene, pose, previous["view"], depth)
    if current is None:
        return None
    start = predict.timestamp()
    path = models["path"].predict(current.inputs["path"])
    selected = predict.timestamp()
    scores = dict(current.controls, path=path)
    for name, model in models.items():
        if name != "path":
            scores[name] = model.predict(current.inputs[name])
    masks = {key: budgets(scores[key]) for key in METHODS}
    done = predict.timestamp()
    elapsed = dict(
        **current.elapsed,
        path=predict.duration(start, selected),
        rankings=predict.duration(start, done),
    )
    return Forecast(current, scores, masks, elapsed)


def measure(result, truth, unseen):
    """Only here do reference surfaces affect outcomes."""
    if (
        truth.shape != quarry.CAMERA.shape
        or not np.isfinite(truth).all()
        or np.any(truth < 0)
        or unseen.shape != truth.shape
        or unseen.dtype != bool
        or np.any(unseen & (truth <= 0))
    ):
        raise ValueError("invalid visibility labels")
    ids = result.scene.indices
    target = truth.ravel()[ids]
    hidden = unseen.ravel()[ids]
    near = target >= FB / 2
    finite = target > 0
    depths = {}
    for name in DEPTHS:
        disparity = result.scene.estimates[name]
        if (
            disparity.shape != target.shape
            or not np.isfinite(disparity).all()
            or np.any(disparity <= 0)
        ):
            raise ValueError("invalid measured support")
        bad = ~quality.good(disparity, target)
        delta = np.abs(disparity[finite] - target[finite])
        cm = 100 * FB * np.abs(1 / disparity[finite] - 1 / target[finite])
        depths[name] = dict(
            wrong=int(bad.sum()),
            near_wrong=int((bad & near).sum()),
            pixels=float(delta.sum(dtype=float)),
            cm=float(cm.sum(dtype=float)),
            over5cm=int((cm > 5).sum()),
        )
    good = quality.good(result.scene.estimates["robust"], target)

    def outcome(accepted):
        if accepted.shape != good.shape or accepted.dtype != bool:
            raise ValueError("invalid acceptance mask")
        return dict(
            kept=int(accepted.sum()),
            wrong=int((accepted & ~good).sum()),
            sky=int((accepted & ~finite).sum()),
            unseen_kept=int((accepted & hidden).sum()),
            unseen_wrong=int((accepted & hidden & ~good).sum()),
            near_kept=int((accepted & near).sum()),
            near_good=int((accepted & near & good).sum()),
        )

    rankings = {}
    for name in METHODS:
        squared = float(np.square(result.scores[name] - good).sum(dtype=float))
        masks = result.masks[name]
        rankings[name] = dict(
            squared=squared, **{k: outcome(masks[k]) for k in BUDGETS}
        )
    return dict(
        pixels=truth.size,
        candidates=len(ids),
        finite=int(finite.sum()),
        all_near=int((truth >= FB / 2).sum()),
        near=int(near.sum()),
        unseen=int(hidden.sum()),
        depth=depths,
        rankings=rankings,
    )


def ratio(num, den):
    return num / den if den else None


def summarize(rows):
    totals = {
        k: sum(r[k] for r in rows)
        for k in ("pixels", "candidates", "finite", "all_near", "near", "unseen")
    }
    n = totals["candidates"]
    depths = {}
    for name in DEPTHS:

        def combined(key):
            return sum(row["depth"][name][key] for row in rows)

        depths[name] = dict(
            failure=ratio(combined("wrong"), n),
            near_failure=ratio(combined("near_wrong"), totals["near"]),
            **{
                k: ratio(combined(k), totals["finite"])
                for k in ("pixels", "cm", "over5cm")
            },
        )
    rankings = {}
    for name in METHODS:
        scores = [row["rankings"][name] for row in rows]
        value = dict(brier=ratio(sum(item["squared"] for item in scores), n))
        for level in BUDGETS:
            counts = {
                k: sum(item[level][k] for item in scores)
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
            kept = counts["kept"]
            value[level] = dict(
                **counts,
                coverage=ratio(kept, n),
                failure=ratio(counts["wrong"], kept),
                unseen_false_fraction=ratio(counts["unseen_wrong"], totals["unseen"]),
                close_recall=ratio(counts["near_good"], totals["all_near"]),
            )
        rankings[name] = value
    return dict(**totals, depth=depths, rankings=rankings)


def decide(sites):
    if set(sites) != set(TEST):
        raise ValueError("incomplete visibility evaluation")
    if not all(item["finite"] and item["candidates"] for item in sites.values()):
        return dict(prefer_path=False, prefer_step=False, reason="no usable site")

    def average(*keys):
        values = []
        for item in sites.values():
            for key in keys:
                item = item[key]
            if item is None:
                return None
            values.append(item)
        return float(np.mean(values))

    depth = {
        method: {
            key: average("depth", method, key)
            for key in ("pixels", "failure", "cm", "over5cm", "near_failure")
        }
        for method in DEPTHS
    }
    summary = {
        method: dict(
            brier=average("rankings", method, "brier"),
            **{
                level: {
                    key: average("rankings", method, level, key)
                    for key in (
                        "coverage",
                        "failure",
                        "unseen_false_fraction",
                        "close_recall",
                    )
                }
                for level in BUDGETS
            },
        )
        for method in METHODS
    }

    def rate(method):
        return summary[method]["p30"]["failure"]

    path_wins = sum(
        site["rankings"]["path"]["p30"]["failure"]
        < site["rankings"]["view"]["p30"]["failure"]
        for site in sites.values()
    )
    step_wins = sum(
        site["depth"]["corrected"]["pixels"] < site["depth"]["robust"]["pixels"]
        for site in sites.values()
    )
    criteria = dict(
        rank=all(rate("path") < rate(k) for k in METHODS if k != "path"),
        sites=path_wins >= 6,
        calibration=all(
            summary["path"]["brier"] <= summary[k]["brier"] for k in ("refit", "frames")
        ),
        wider=all(
            summary["path"]["p70"]["failure"] <= summary[k]["p70"]["failure"]
            for k in ("refit", "frames")
        ),
    )
    extra = dict(
        rank=rate("path") < rate("endpoint"),
        calibration=summary["path"]["brier"] < summary["endpoint"]["brier"],
    )
    update = all(
        depth["corrected"][key] < depth[k][key]
        for k in ("robust", "learned")
        for key in ("pixels", "failure")
    )
    return dict(
        prefer_path=all(criteria.values()),
        checks=criteria,
        path_vs_endpoint=extra,
        path_wins=path_wins,
        prefer_step=update and step_wins >= 6,
        step_wins=step_wins,
        depth=depth,
        rankings=summary,
    )


def evaluate(seed, previous, depth, models):
    if seed not in TEST:
        raise ValueError("unexpected visibility evaluation site")
    rows, times = [], []
    failed = None
    start = predict.timestamp()
    try:
        scene, ref = survey.reconstruct(seed, previous["prior"], labels=True)
    except motion.Lost as error:
        failed = str(error)
    elapsed = predict.duration(start, predict.timestamp())
    requests = []
    empty = []
    if failed is None:
        field = quarry.terrain(seed)
        for request in queries.requested(field, ref.poses[0]):
            requests.append(request.index)
            result = forecast(scene, request.camera_from_map, previous, depth, models)
            if result is None:
                empty.append(request.index)
                continue
            _, truth = quarry.picture(field, quarry.CAMERA, request.pose)
            unseen = scan.unseen(truth, ref, request.pose)
            rows.append(dict(index=request.index, **measure(result, truth, unseen)))
            times.append(dict(index=request.index, **result.elapsed))
            del result
    return dict(
        seed=seed,
        failed_map=failed,
        requested=requests,
        no_candidates=empty,
        queries=rows,
        summary=summarize(rows),
    ), dict(map=elapsed, queries=times)


def run(study):
    previous, depth, models, key = fit.load(study)
    folder = study / "visibility"
    code = digest(Path(__file__).read_bytes())
    sites, hashes = {}, []
    for seed in TEST:
        data, times = evaluate(seed, previous, depth, models)
        raw = canonical(dict(code=code, model=key, **data))
        seal(folder / f"site-{seed}.json", raw)
        seal(
            folder / f"site-{seed}-time.json",
            canonical(dict(measurements=digest(raw), **times)),
        )
        sites[seed] = data["summary"]
        hashes.append(digest(raw))
        ranks = sites[seed]["rankings"]
        print(
            "site",
            seed,
            len(data["queries"]),
            sites[seed]["candidates"],
            {k: ranks[k]["p30"]["failure"] for k in METHODS},
            flush=True,
        )
    choice = decide(sites)
    seal(folder / "decision.json", canonical(dict(model=key, sites=hashes, **choice)))
    print(
        {k: v for k, v in choice.items() if k not in ("rankings", "depth")}, flush=True
    )


def validate(study):
    """Recompute every summary and decision, checking source and measurement identity."""
    _, _, _, key = fit.load(study)
    folder = study / "visibility"
    code = digest(Path(__file__).read_bytes())
    sites, hashes = {}, []
    for seed in TEST:
        raw = (folder / f"site-{seed}.json").read_bytes()
        item = parse(raw)
        timing = parse((folder / f"site-{seed}-time.json").read_bytes())
        ids = [q["index"] for q in item["queries"]]
        if (
            raw != canonical(item)
            or item["code"] != code
            or item["model"] != key
            or item["seed"] != seed
            or item["summary"] != summarize(item["queries"])
            or ids != [q["index"] for q in timing["queries"]]
            or sorted(ids + item["no_candidates"]) != item["requested"]
            or sorted(set(item["requested"])) != item["requested"]
            or not set(item["requested"]).issubset({0, 1, 2})
            or (item["failed_map"] is not None and item["requested"])
            or timing["measurements"] != digest(raw)
        ):
            raise ValueError("inconsistent visibility evidence")
        for q in item["queries"]:
            n = q["candidates"]
            for name in METHODS:
                scores = q["rankings"][name]
                if scores["p30"]["kept"] != max(1, int(n * 0.30)) or scores["p70"][
                    "kept"
                ] != max(1, int(n * 0.70)):
                    raise ValueError("different visibility quota")
        hashes.append(digest(raw))
        sites[seed] = item["summary"]
    expected = dict(model=key, sites=hashes, **decide(sites))
    if (folder / "decision.json").read_bytes() != canonical(expected):
        raise ValueError("inconsistent visibility decision")
    return expected


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="surface model directory")
    parser.add_argument(
        "--verify", action="store_true", help="check existing measurements only"
    )
    args = parser.parse_args()
    if not args.verify:
        run(args.study)
    print("verified", digest(canonical(validate(args.study))))


if __name__ == "__main__":
    main()
