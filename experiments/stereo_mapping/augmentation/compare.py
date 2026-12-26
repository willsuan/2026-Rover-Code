"""Compare all fitted models on the same withheld terrain and optional cart clips."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, seal
from stereo_odometry.window.source import resolve
from .. import collect, evaluate, memory, quality, quarry
from . import ARMS, ENVIRONMENTS, LENGTH, STARTS, TEST, Timer, fit, inference, scenes


def mean(values):
    return float(np.mean(values, dtype=float))


def scores(result, previous, target, truth):
    """Only finished predictions reach the label pass."""

    def error(image):
        return mean(np.abs(image.astype(np.float32, copy=False) - target))

    row = dict(carry=error(previous), baseline=error(result.baseline), arms={})
    observed = result.observation
    if observed.refusal is not None:
        for arm in ARMS:
            row["arms"][arm] = dict(mae=row["carry"])
        return dict(**row, status="lost", reason=observed.refusal, coverage=0.0)
    ids = observed.features.indices
    row.update(status="ok", coverage=len(ids) / target.size)
    if truth is not None:
        depth = truth.ravel()[ids]
        d = observed.features.data[:, quality.D]
        good = quality.good(d, depth)
        visible = depth > 0
        row.update(bad=mean(~good), sky=mean(~visible))
        if visible.any():
            row["disparity"] = mean(np.abs(d[visible] - depth[visible]))
    for arm in ARMS:
        estimate = result.estimates[arm]
        residual = np.abs(estimate.image.ravel()[ids] - target.ravel()[ids])
        half = np.log(10.0) * estimate.scale
        entry = dict(
            mae=error(estimate.image),
            supported=mean(residual),
            interval=mean(residual <= half),
            half_width=mean(half),
        )
        if truth is not None:
            prob = estimate.geometry.probability
            gate = prob >= quality.CUTOFF
            entry.update(
                brier=mean((prob - good) ** 2),
                bad70=evaluate.rank_error(~good, -prob),
                accepted_pixels=int(gate.sum()),
                failed_pixels=int((gate & ~good).sum()),
            )
            if visible.any():
                corrected = estimate.geometry.disparity[visible]
                entry["disparity"] = mean(np.abs(corrected - depth[visible]))
        row["arms"][arm] = entry
    return row


def advance(history, pair, models, ordinal, truth=None):
    result = inference.predict(history, pair.left, models, ordinal)
    row = scores(result, history.pair.right, pair.right, truth)
    start = Timer.start()
    current = memory.update(pair, result.observation.step)
    elapsed = dict(**result.timing, update=start.milliseconds())
    return current, row, elapsed


def summarize(rows, pixels):
    if not rows:
        raise ValueError("no camera trials")

    def averages(items, keys):
        return {
            key: mean([r[key] for r in items if key in r])
            for key in keys
            if any(key in r for r in items)
        }

    info = averages(rows, ("carry", "baseline", "coverage", "bad", "sky", "disparity"))
    info.update(
        attempts=len(rows),
        refused=sum(row["status"] == "lost" for row in rows),
        arms={},
    )
    for arm in ARMS:
        values = [row["arms"][arm] for row in rows]
        stats = averages(
            values,
            (
                "mae",
                "supported",
                "interval",
                "half_width",
                "brier",
                "bad70",
                "disparity",
            ),
        )
        if any("accepted_pixels" in item for item in values):
            accepted = sum(item.get("accepted_pixels", 0) for item in values)
            failed = sum(item.get("failed_pixels", 0) for item in values)
            stats["accepted"] = accepted / (pixels * len(rows))
            if accepted:
                stats["failure"] = failed / accepted
        info["arms"][arm] = stats
    return info


def held(seed, models):
    if seed not in TEST:
        raise ValueError("unknown evaluation terrain")
    cv.setRNGSeed(collect.SEED)
    start = Timer.start()
    field = quarry.terrain(seed)
    rendering = [start.milliseconds()]
    rows = {key: [] for key in ENVIRONMENTS}
    timing = []
    for first in STARTS:
        histories = {}
        frames = scenes.sequence(field, seed, first, test=True)
        for ordinal in range(LENGTH):
            start = Timer.start()
            frame = next(frames)
            rendering.append(start.milliseconds())
            for key in ENVIRONMENTS:
                start = Timer.start()
                pair = frame.capture(key).pair
                rendering.append(start.milliseconds())
                if not ordinal:
                    histories[key] = memory.update(pair, None)
                    continue
                histories[key], row, elapsed = advance(
                    histories[key], pair, models, ordinal, frame.right.disparity
                )
                rows[key].append(dict(index=frame.index, **row))
                timing.append(
                    dict(
                        index=frame.index,
                        environment=key,
                        status=row["status"],
                        **elapsed,
                    )
                )
    totals = {key: sum(item[key] for item in rendering) for key in ("wall", "cpu")}
    result = {key: summarize(items, pair.left.size) for key, items in rows.items()}
    return dict(rows=rows, summary=result), dict(inference=timing, rendering=totals)


def recommendation(sites):
    """Apply the predeclared site-level comparison separately to each endpoint."""
    if set(sites) != set(TEST) or any(
        set(site) != set(ENVIRONMENTS) for site in sites.values()
    ):
        raise ValueError("incomplete held grid")
    out = {}
    for metric in ("mae", "brier"):
        missing = [
            [seed, environment, arm]
            for seed in TEST
            for environment in ENVIRONMENTS
            for arm in ARMS
            if metric not in sites[seed][environment]["arms"][arm]
        ]
        if missing:
            # No support for an entire condition means no observed Brier score.
            # Never silently drop the terrain when applying the decision rule.
            out[metric] = dict(prefer_spatial=False, missing=missing)
            continue

        def table(environments):
            return np.array(
                [
                    [
                        mean(
                            [sites[seed][e]["arms"][arm][metric] for e in environments]
                        )
                        for arm in ARMS
                    ]
                    for seed in TEST
                ]
            )

        perturbed = table(ENVIRONMENTS[1:])
        clean = table(["clean"])
        overall = perturbed.mean(axis=0)
        clean_mean = clean.mean(axis=0)
        wins = int(np.sum(perturbed[:, 2] < perturbed[:, :2].min(axis=1)))
        out[metric] = dict(
            order=list(ARMS),
            sites=list(TEST),
            perturbed=perturbed.tolist(),
            clean=clean.tolist(),
            means=overall.tolist(),
            clean_means=clean_mean.tolist(),
            wins=wins,
            prefer_spatial=bool(
                overall[2] < min(overall[:2])
                and wins >= 5
                and clean_mean[2] <= 1.02 * clean_mean[0]
            ),
        )
    return out


def recorded(root, models):
    """External diagnostic. Use only the development section, without survey data."""
    cv.setRNGSeed(collect.SEED)
    route = resolve(8)
    windows = np.rint(np.linspace(route.first, route.last - LENGTH + 1, 12)).astype(int)
    if np.min(np.diff(windows)) < LENGTH:
        raise ValueError("overlapping cart windows")
    scheduled = {first + i: i for first in windows for i in range(LENGTH)}
    rows = []
    timing = []
    gaps = []
    history = None
    previous_us = 0
    for index, stamp, pair in route.frames(root):
        if index not in scheduled:
            continue
        ordinal = scheduled[index]
        if ordinal == 0 or stamp - previous_us > collect.GAP_US:
            if ordinal:
                gaps.append(index)
            history = memory.update(pair, None)
        else:
            history, row, elapsed = advance(history, pair, models, ordinal)
            rows.append(dict(index=index, stamp_us=stamp, **row))
            timing.append(dict(index=index, status=row["status"], **elapsed))
        previous_us = stamp
    if len(rows) + len(gaps) != len(windows) * (LENGTH - 1):
        raise ValueError("incomplete cart windows")
    result = dict(
        section=8,
        archive=route.archive,
        windows=windows.tolist(),
        gaps=gaps,
        rows=rows,
        summary=summarize(rows, pair.left.size),
    )
    return result, dict(inference=timing)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--cart", type=Path, help="Only score the separate section 08 check"
    )
    args = parser.parse_args()
    opencv = fit.checks()
    output = args.directory
    models, key = fit.load(output)

    def save(name, observations, timing):
        raw = canonical(dict(model=key, opencv=opencv, **observations))
        seal(output / (name + ".json"), raw)
        seal(
            output / (name + "-time.json"),
            canonical(dict(measurements=digest(raw), milliseconds=timing)),
        )
        return digest(raw)

    if args.cart is not None:
        observations, timing = recorded(args.cart, models)
        save("cart-08", observations, timing)
        print(observations["summary"], flush=True)
        return

    summaries = {}
    hashes = []
    for seed in TEST:
        observations, timing = held(seed, models)
        summaries[seed] = observations["summary"]
        hashes.append(
            save("site-" + str(seed), dict(seed=seed, **observations), timing)
        )
        print(
            "site",
            seed,
            {
                env: [round(data["arms"][arm]["mae"], 4) for arm in ARMS]
                for env, data in summaries[seed].items()
            },
            flush=True,
        )
    decision = recommendation(summaries)
    seal(
        output / "decision.json",
        canonical(dict(model=key, measurements=hashes, **decision)),
    )
    print(decision, flush=True)


if __name__ == "__main__":
    main()
