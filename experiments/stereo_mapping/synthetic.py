"""Train and evaluate on disjoint procedural sites, with renderer labels isolated."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_odometry import motion
from study_io.opencv import serial
from . import (
    boulders,
    collect,
    evaluate,
    filter,
    geometry,
    memory,
    quality,
    quarry,
    rays,
    render,
)

TRAIN = (1011, 1019, 1031, 1051)
DEV = (1063, 1069)
TEST = (1087, 1103, 1117)
COUNT = 84


def identity():
    return {
        path.name: digest(path.read_bytes())
        for path in map(
            Path,
            (
                __file__,
                quarry.__file__,
                boulders.__file__,
                quality.__file__,
                render.__file__,
                filter.__file__,
                rays.__file__,
                memory.__file__,
                geometry.__file__,
                collect.__file__,
                evaluate.__file__,
            ),
        )
    }


def examples(seed):
    if seed not in TRAIN + DEV:
        raise ValueError("not a procedural development site")
    rng = np.random.default_rng(collect.SEED + seed)
    cv.setRNGSeed(collect.SEED)
    history = None
    rows, groups = [], []
    for index, _, pair, reference in quarry.frames(seed, COUNT):
        step = None
        if history is not None:
            try:
                step = memory.predict(history, pair.left)
            except motion.Lost:
                pass
        if step is not None:
            features = rays.describe(
                history.pair,
                pair.left,
                step.right_prior,
                step.pose.current_from_previous,
                rng=rng,
                limit=collect.SAMPLES,
            )
            ids = features.indices
            rows.append(
                np.column_stack(
                    (
                        features.data,
                        pair.right.ravel()[ids],
                        reference.right_d.ravel()[ids],
                    )
                )
            )
            groups.append([index, len(ids)])
        history = memory.update(pair, step)
    values = np.concatenate(rows)
    print("site", seed, "rays", len(values), flush=True)
    return values, dict(seed=seed, groups=groups, sha256=digest(values.tobytes()))


def train_all(output):
    import torch
    from . import train

    checks = serial()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    def collect_sites(seeds):
        rows, info = zip(*(examples(seed) for seed in seeds), strict=True)
        value = np.concatenate(rows)
        return value[:, :-2], value[:, -2], value[:, -1], list(info)

    x, y, d, training = collect_sites(TRAIN)
    a, b, q, validation = collect_sites(DEV)
    bundle = dict(
        domain="quarry",
        version=1,
        columns=list(rays.INPUT),
        code=identity(),
        training=training,
        validation=validation,
        samples=[len(x), len(a)],
        models={},
        epochs={},
        torch=str(torch.__version__),
        opencv=checks,
        numpy=np.__version__,
        train_code=digest(Path(train.__file__).read_bytes()),
    )
    for kind in filter.KINDS:
        model, history = train.fit(kind, (x, y), (a, b))
        bundle["models"][kind] = model.export()
        bundle["epochs"][kind] = history
        print(kind, min(history), flush=True)
    geometry, history = quality.fit((x, d), (a, q))
    bundle["geometry"] = geometry.export()
    bundle["epochs"]["geometry"] = history
    seal(output / "model.json", canonical(bundle))
    print("model", filter.load(output / "model.json")[1], flush=True)


def geometry_metrics(predicted, estimate, truth):
    """A label pass over precomputed forecasts, including false sky support."""
    seen = predicted.seen
    if not np.array_equal(estimate.disparity > 0, seen):
        raise ValueError("inconsistent forecast support")
    d = predicted.step.right_prior.d
    shared = seen & predicted.seen_single & (truth > 0)
    if not shared.any():
        return {}
    out = dict(visible=float(shared.mean()))
    for name, depth in (
        ("single", predicted.single.d),
        ("fused", d),
        ("corrected", estimate.disparity),
    ):
        error = np.abs(depth[shared] - truth[shared])
        out[name + "_mae"] = float(error.mean(dtype=float))
        out[name + "_bad1"] = float((error > 1).mean())
        out[name + "_relative10"] = float((error > 0.1 * depth[shared]).mean())
    bad = ~quality.good(d[seen], truth[seen])
    score = estimate.probability[seen]
    gate = score >= quality.CUTOFF
    out["bad"] = float(bad.mean())
    out["sky"] = float((truth[seen] == 0).mean())
    out["accepted"] = float(gate.sum() / truth.size)
    if gate.any():
        out["accepted_bad"] = float(bad[gate].mean())
    for name, cost in (
        ("weight", predicted.scale["geometry"][seen]),
        ("brightness", predicted.scale["temporal"][seen]),
        ("texture", -predicted.scale["texture"][seen]),
        ("learned", -score),
    ):
        out["retained_" + name] = evaluate.rank_error(bad, cost)
    return out


def site(seed, models, reliability):
    cv.setRNGSeed(collect.SEED)
    history = None
    rows = []
    state = initial = np.eye(4)
    continuous = True
    for i, t, pair, ref in quarry.frames(seed, COUNT):
        row = dict(index=i, stamp_us=t)
        step = None
        if history is None:
            row["status"] = "start"
            initial = motion.invert(ref.pose)
        else:
            try:
                result = render.form(history, pair.left, models)
            except motion.Lost as exc:
                continuous = False
                row.update(status="lost", reason=str(exc))
                row.update(evaluate.refusal(history, pair.left, pair.right))
            else:
                step = result.step
                estimate = reliability.image(history.pair, pair.left, step)
                row.update(status="ok", inliers=step.pose.inliers)
                row.update(evaluate.scores(result, pair.right))
                row["geometry"] = geometry_metrics(result, estimate, ref.right_d)
                if continuous:
                    state = state @ motion.invert(step.pose.current_from_previous)
                    error = state[:3, 3] - (initial @ ref.pose)[:3, 3]
                    row["position_error_m"] = float(np.linalg.norm(error))
        history = memory.update(pair, step)
        rows.append(row)
    summary = evaluate.summarize(rows)
    geometry = [row["geometry"] for row in rows if row.get("geometry")]
    keys = sorted({key for row in geometry for key in row})
    summary["geometry_frames"] = len(geometry)
    summary["geometry"] = {
        key: float(np.mean([row[key] for row in geometry if key in row]))
        for key in keys
    }
    summary["endpoint_m"] = rows[-1].get("position_error_m")
    return dict(seed=seed, frames=rows, summary=summary)


def score_all(output):
    checks = serial()
    path = output / "model.json"
    models, key = filter.load(path)
    bundle = parse(path.read_bytes())
    if (
        bundle["code"] != identity()
        or [row["seed"] for row in bundle["training"]] != list(TRAIN)
        or [row["seed"] for row in bundle["validation"]] != list(DEV)
    ):
        raise ValueError("procedural training identity")
    reliability = quality.Model.load(bundle)
    for seed in TEST:
        result = site(seed, models, reliability)
        raw = canonical(dict(**result, model=key, opencv=checks))
        seal(output / f"site-{seed}.json", raw)
        print("site", seed, result["summary"]["all"], flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "score"))
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.mode == "train":
        train_all(a.output)
    else:
        score_all(a.output)


if __name__ == "__main__":
    main()
