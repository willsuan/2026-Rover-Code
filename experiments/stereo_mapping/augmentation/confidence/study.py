"""Matched recalibration on new terrain and a separate exposure stress."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_quality.data import Images
from ... import collect, evaluate, quality, quarry
from .. import ENVIRONMENTS, Timer, fit, scenes
from . import ARMS, DEV, RETAIN, STARTS, TEST, TRAIN, calibrate, history

STRESS = "gain"


def identity():
    return {
        name: digest((Path(__file__).parent / name).read_bytes())
        for name in (
            "__init__.py",
            "calibrate.py",
            "history.py",
            "study.py",
            "PROTOCOL.md",
        )
    }


def perturb(pair, ordinal):
    """Apply a left-only periodic gain after readout, keeping black exactly black."""
    factor = 1 + 0.42 * np.cos(2 * np.pi * ordinal / 7)
    left = np.rint(np.clip(pair.left * factor, 0, 255)).astype(np.uint8)
    return Images(pair.camera, left, pair.right)


def predict(models, observed, ordinal):
    if observed.reason:
        return {}, {}
    elapsed = {}
    outputs = dict(frozen=observed.probability)
    order = ARMS[1:]
    j = ordinal % len(order)
    for name in order[j:] + order[:j]:
        timer = Timer.start()
        outputs[name] = models[name].predict(observed.rows)
        elapsed[name] = timer.milliseconds()
    return outputs, elapsed


def sequence(seed, frozen, models=None):
    if (models is None and seed not in TRAIN + DEV) or (
        models is not None and seed not in TEST
    ):
        raise ValueError("unexpected confidence split")
    cv.setRNGSeed(collect.SEED)
    first = STARTS[(TRAIN + DEV + TEST).index(seed) % len(STARTS)]
    conditions = ENVIRONMENTS + ((STRESS,) if models is not None else ())
    states = {}
    for ordinal, frame in enumerate(
        scenes.sequence(quarry.terrain(seed), seed, first, test=True)
    ):
        for condition in conditions:
            if condition == STRESS:
                pair = perturb(frame.capture("compound").pair, ordinal)
            else:
                pair = frame.capture(condition).pair
            if ordinal == 0:
                states[condition] = history.update(pair, None)
                continue
            observed = history.observe(states[condition], pair.left, frozen)
            outputs, timing = (
                predict(models, observed, ordinal) if models is not None else ({}, {})
            )
            # This handoff reveals only the label to the outer scorer. Actual
            # stereo enters the history on resumption, after the consumer scores.
            yield (
                frame.index,
                condition,
                observed,
                outputs,
                frame.right.disparity,
                timing,
            )
            states[condition] = history.update(pair, observed)


def examples(seeds, frozen):
    chunks = []
    groups = []
    for seed in seeds:
        rng = np.random.default_rng([719, seed])
        schedule = []
        for index, condition, item, _, truth, _ in sequence(seed, frozen):
            row = dict(index=index, condition=condition)
            if item.reason:
                schedule.append(dict(**row, refusal=item.reason, samples=0))
                continue
            n = min(collect.SAMPLES, len(item.indices))
            keep = np.sort(rng.choice(len(item.indices), n, replace=False))
            ids = item.indices[keep]
            labels = quality.good(
                item.step.right_prior.d.ravel()[ids], truth.ravel()[ids]
            )
            chunk = np.column_stack((item.rows[keep], labels))
            chunks.append(chunk)
            schedule.append(dict(**row, samples=n, sha256=digest(chunk.tobytes())))
        groups.append(dict(seed=seed, schedule=schedule))
        print(
            "terrain", seed, "samples", sum(t["samples"] for t in schedule), flush=True
        )
    x = np.concatenate(chunks)
    return (x[:, :-1], x[:, -1]), groups


def train(frozen, key, output):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    source = identity()
    training, groups = examples(TRAIN, frozen)
    validation, dev = examples(DEV, frozen)
    scalar = calibrate.scalar(*training)
    parameters = dict(platt=scalar.export())
    losses = {}
    for arm in ("local", "temporal"):
        model, trace = calibrate.residual(arm, training, validation)
        parameters[arm] = model.export()
        losses[arm] = trace
        print(arm, min(trace), flush=True)
    if identity() != source:
        raise ValueError("changed confidence protocol")
    info = dict(
        source=source,
        parent=key,
        features=list(history.FEATURES),
        training=groups,
        selection=dev,
        parameters=parameters,
        losses=losses,
        torch=str(torch.__version__),
        numpy=np.__version__,
        opencv=cv.__version__,
    )
    seal(output / "correction.json", canonical(info))
    print("correction", load(output, key)[1], flush=True)


def load(output, parent):
    path = output / "correction.json"
    if path.stat().st_size > 500_000:
        raise ValueError("oversized recalibration")
    raw = path.read_bytes()
    item = parse(raw)
    if (
        canonical(item) != raw
        or item["parent"] != parent
        or item["source"] != identity()
        or item["features"] != list(history.FEATURES)
        or [row["seed"] for row in item["training"]] != list(TRAIN)
        or [row["seed"] for row in item["selection"]] != list(DEV)
        or set(item["parameters"]) != set(ARMS[1:])
    ):
        raise ValueError("changed calibration conditions")
    return {
        name: calibrate.Model(
            name, {k: np.asarray(v, np.float32) for k, v in part.items()}
        )
        for name, part in item["parameters"].items()
    }, digest(raw)


def scores(observed, outputs, truth):
    if observed.reason:
        return dict(status="lost", reason=observed.reason, pixels=truth.size, hits=0)
    ids = observed.indices
    good = quality.good(observed.step.right_prior.d.ravel()[ids], truth.ravel()[ids])
    arms = {}
    for name, p in outputs.items():
        gate = p >= quality.CUTOFF
        arms[name] = dict(
            brier=float(np.mean((p - good) ** 2, dtype=float)),
            bad25=evaluate.rank_error(~good, -p, RETAIN),
            accepted=int(gate.sum()),
            failures=int((gate & ~good).sum()),
            expected_failures=float(np.sum(1 - p[gate], dtype=float)),
        )
    return dict(status="ok", pixels=truth.size, hits=len(ids), arms=arms)


def summarize(rows):
    valid = [r for r in rows if r["status"] == "ok"]
    pixels = sum(r["pixels"] for r in rows)
    arms = {}
    for arm in ARMS:
        items = [r["arms"][arm] for r in valid]

        def average(key):
            return float(np.mean([item[key] for item in items])) if items else None

        accepted = sum(item["accepted"] for item in items)

        def risk(key):
            return sum(item[key] for item in items) / accepted if accepted else None

        arms[arm] = dict(
            coverage=accepted / pixels,
            failure=risk("failures"),
            predicted_failure=risk("expected_failures"),
            brier=average("brier"),
            bad25=average("bad25"),
        )
    return dict(
        attempts=len(rows),
        refused=len(rows) - len(valid),
        support=sum(r["hits"] for r in valid) / pixels,
        arms=arms,
    )


def decision(sites):
    if set(sites) != set(TEST):
        raise ValueError("incomplete confidence study")

    def series(condition, arm, key):
        return [item[condition]["arms"][arm][key] for item in sites.values()]

    scores = series("compound", "temporal", "brier")
    failures = series("compound", "temporal", "failure")
    if None in scores or None in failures:
        return dict(prefer_temporal=False, reason="empty selection or support")
    wins = sum(
        a < b for a, b in zip(scores, series("compound", "local", "brier"), strict=True)
    )
    reliable = sum(p <= 0.05 for p in failures)
    means = {
        metric: {arm: float(np.mean(series("compound", arm, metric))) for arm in ARMS}
        for metric in ("brier", "bad25")
    }
    ratios = {}
    for env in ("compound", "clean"):
        base = np.mean(series(env, "frozen", "coverage"))
        ratios[env] = (
            float(np.mean(series(env, "temporal", "coverage")) / base) if base else 0
        )
    best = all(
        row["temporal"] < min(row[k] for k in ARMS[:-1]) for row in means.values()
    )
    passed = (
        best
        and wins >= 5
        and reliable >= 5
        and ratios["compound"] >= 0.5
        and ratios["clean"] >= 0.95
    )
    return dict(
        prefer_temporal=passed,
        means=means,
        brier_wins=wins,
        within_threshold=reliable,
        retained=ratios,
    )


def compare(frozen, parent, output):
    models, key = load(output, parent)
    sites = {}
    hashes = []
    for seed in TEST:
        rows = {k: [] for k in ENVIRONMENTS + (STRESS,)}
        timing = []
        for index, condition, item, outputs, truth, elapsed in sequence(
            seed, frozen, models
        ):
            rows[condition].append(dict(index=index, **scores(item, outputs, truth)))
            if not item.reason:
                timing.append(
                    dict(index=index, condition=condition, **item.timing, **elapsed)
                )
        summary = {k: summarize(v) for k, v in rows.items()}
        sites[seed] = summary
        raw = canonical(dict(model=key, seed=seed, rows=rows, summary=summary))
        hashes.append(digest(raw))
        seal(output / f"site-{seed}.json", raw)
        seal(
            output / f"site-{seed}-time.json",
            canonical(dict(measurements=digest(raw), milliseconds=timing)),
        )
        print("terrain", seed, summary["compound"]["arms"]["temporal"], flush=True)
    result = decision(sites)
    seal(
        output / "decision.json",
        canonical(dict(model=key, measurements=hashes, **result)),
    )
    print(result, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "compare"))
    parser.add_argument(
        "appearance", type=Path, help="directory with the original augmentation model"
    )
    args = parser.parse_args()
    fit.checks()
    models, parent = fit.load(args.appearance)
    run = train if args.mode == "fit" else compare
    run(models["spatial"].geometry, parent, args.appearance / "confidence")


if __name__ == "__main__":
    main()
