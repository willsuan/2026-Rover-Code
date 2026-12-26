"""Measure height and obstacle sensitivity under a calibrated false alarm budget."""

from __future__ import annotations

import argparse
from pathlib import Path
import math
import cv2 as cv
import numpy as np

from active_grasp import bundles, surfaces, summary
from grasp_revisit import recording as R
from rover_replay.records import canonical, digest
from . import data, models as M, observe as O

KERNELS = (*O.METHODS, *O.MODELS)
REGIONS = surfaces.REGIONS
VALUES = ("mse_mm2", "bias_mm", "above_4mm", "alert")
TAIL = 0.01


def observe(obs, predictors):
    """Freeze metric heights and alert scores before the rendering is inspected."""
    mm_values, alert = [], []
    for i, eye in enumerate(obs.eyes):
        idx = np.flatnonzero(eye.keep)
        x = obs.features(i, idx)
        hs = [eye.mm[k].ravel()[idx] for k in O.METHODS]
        scores = hs.copy()
        for k in O.MODELS:
            h, logit = predictors[k](x)
            hs.append(h)
            scores.append(logit)
        mm_values.append(np.stack(hs, axis=1))
        alert.append(np.stack(scores, axis=1))
    values = np.concatenate(mm_values)
    scores = np.concatenate(alert)
    if not np.isfinite(values).all() or not np.isfinite(scores).all():
        raise ValueError("invalid height estimate")
    return values, scores


def expected(item, obs, rgbd):
    y = []
    masks = {k: [] for k in REGIONS}
    for i, eye in enumerate(obs.eyes):
        truth, areas = data.targets(item, obs, rgbd, i)
        y.append(1000 * truth[eye.keep])
        for k, v in areas.items():
            masks[k].append(v)
    return np.concatenate(y), {k: np.stack(v) for k, v in masks.items()}


def order_statistic(scores):
    n = len(scores)
    rank = math.ceil((1 - TAIL) * (n + 1))
    if n < 100 or rank > n or not np.isfinite(scores).all():
        raise ValueError("insufficient alarm calibration")
    return np.sort(scores, axis=0)[rank - 1]


def calibrate(kernel, predictors, pilot):
    values, keys = [], []
    for i in range(6 if pilot else data.SIZES["calibration"]):
        item = data.fixture("calibration", i, pilot)
        (obs, _), original, key = data.capture(item, 9, kernel)
        keys.append(key)
        _, logits = observe(obs, predictors)
        _, areas = expected(item, obs, original)
        keep = np.stack([eye.keep for eye in obs.eyes])
        values.append(logits[areas["nearby_table"][keep]])
        if (i + 1) % 24 == 0:
            print("calibration", i + 1, flush=True)
    array = np.concatenate(values)
    thresholds = order_statistic(array)
    return dict(
        captures=digest(canonical(keys)),
        rays=len(array),
        tail=TAIL,
        limits=dict(zip(KERNELS, thresholds.tolist(), strict=True)),
    )


def reduce(values, scores, truth, threshold, subset):
    if not subset.any():
        return None
    delta = values[subset].astype(np.float64) - truth[subset, None]
    return np.stack(
        [
            np.square(delta).mean(0),
            delta.mean(0),
            (values[subset] >= M.LEVEL_MM).mean(0),
            (scores[subset] > threshold).mean(0),
        ],
        axis=1,
    ).tolist()


def trial(part, i, kernel, predictors, calibration, pilot):
    item = data.fixture(part, i, pilot)
    observations, original, key = data.capture(item, 9, kernel)
    results = [observe(obs, predictors) for obs in observations]
    # These columns contain only measured depth values and direct support.
    indexes = [KERNELS.index(k) for k in ("point", "temporal", "range")]
    for nominal, changed in zip(*results, strict=True):
        if not np.array_equal(nominal[:, indexes], changed[:, indexes]):
            raise ValueError("appearance changed the depth control")
    obs = observations[0]
    truth, area = expected(item, obs, original)
    mask = np.stack([v.keep for v in obs.eyes])
    limit = np.array([calibration["limits"][k] for k in KERNELS])
    return dict(
        seed=item.seed,
        capture=key,
        regions={
            k: dict(
                visible=int(z.sum()),
                measured=int(z[mask].sum()),
                conditions={
                    name: reduce(v, s, truth, limit, z[mask])
                    for name, (v, s) in zip(data.CONDITIONS, results, strict=True)
                },
            )
            for k, z in area.items()
        },
    )


def compare(y):
    def metric(key, field):
        return y[:, KERNELS.index(key), VALUES.index(field)]

    return dict(
        methods={
            k: dict(zip(VALUES, y[:, i].mean(0).tolist(), strict=True))
            for i, k in enumerate(KERNELS)
        },
        paired_minus_control={
            k: {
                field: summary.estimate(
                    metric("paired", field) - metric(k, field), percent=field == "alert"
                )
                for field in ("alert", "mse_mm2")
            }
            for k in KERNELS
            if k != "paired"
        },
    )


def report(rows):
    result = {}
    for region in REGIONS:
        items = [r["regions"][region] for r in rows]
        seen = [q for q in items if q["measured"]]
        result[region] = dict(
            scenes=len(seen),
            visible=sum(x["visible"] for x in items),
            measured=sum(x["measured"] for x in items),
            conditions={
                k: compare(np.asarray([q["conditions"][k] for q in seen]))
                for k in data.CONDITIONS
            }
            if seen
            else {},
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    b = bundles.load()
    predictors, key = M.load(a.weights, a.pilot)
    cv.setNumThreads(0)
    limits = calibrate(b.model, predictors, a.pilot)
    evidence = {}
    groups = {}
    for part in ("small", "large"):
        rows = []
        for i in range(6 if a.pilot else data.SIZES[part]):
            rows.append(trial(part, i, b.model, predictors, limits, a.pilot))
            if (i + 1) % 24 == 0:
                print(part, i + 1, flush=True)
        evidence[part] = rows
        groups[part] = report(rows)
        if part == "large":
            groups["low"] = report(rows[0::2])
            groups["thin"] = report(rows[1::2])
        for region in ("block_top", "nearby_table"):
            group = groups[part][region]
            if group["scenes"]:
                print(
                    part, region, group["conditions"]["nominal"]["methods"], flush=True
                )
    doc = dict(
        format="table-ray-score-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        model=key,
        scorer=digest(Path(__file__).read_bytes()),
        parts=dict(
            small="small", large="low and thin", low="large[::2]", thin="large[1::2]"
        ),
        kernels=list(KERNELS),
        values=list(VALUES),
        calibration=limits,
        groups=groups,
        rows=evidence,
    )
    print(R.save(a.output, canonical(doc) + b"\n", a.verify))


if __name__ == "__main__":
    main()
