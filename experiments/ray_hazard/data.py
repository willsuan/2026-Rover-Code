"""Simulated ray supervision and deliberately disjoint fixture partitions."""

from __future__ import annotations

from dataclasses import replace
import cv2 as cv
import numpy as np

from active_grasp import calibrate, surfaces
from grasp_revisit import recording as R, trial as T
from grip_search.archive import Small
from near_surface import archive as earlier
from rover_replay.records import canonical, digest, natural

from . import observe as O


SIZES = dict(fit=288, dev=48, calibration=96, small=192, large=144)
BASE = 1285200000
PILOT = 1285220000
CONDITIONS = ("nominal", "pattern")
SAMPLES = 176


def fixture(part, i, pilot=False):
    natural(i, 0, (6 if pilot else SIZES[part]) - 1)
    seed = (PILOT if pilot else BASE) + 1000 * list(SIZES).index(part) + i
    if part == "large":
        return T.Scene(seed, "low" if i % 2 == 0 else "thin", "holes")
    return Small(seed, "low", "holes")


def capture(item, n, kernel):
    """Freeze features for both appearances before reading renderer labels."""
    if n not in (5, 9):
        raise ValueError("unsupported burst")
    spec, rgb, depth = calibrate.unpack(item)
    record = R.prepare(spec, rgb, depth)
    pair = record.final if n == 9 else record.initial
    changed = earlier.pattern(rgb, item.seed)
    alternate = tuple(
        replace(v, image=replace(v.image, rgb=changed[i, n - 1]))
        for i, v in enumerate(pair)
    )
    observations = (
        O.extract(pair, rgb[:, :n], depth[:, :n], kernel),
        O.extract(alternate, changed[:, :n], depth[:, :n], kernel),
    )
    for x, y in zip(*(p.eyes for p in observations), strict=True):
        if not np.array_equal(x.values[:, : O.DEPTH], y.values[:, : O.DEPTH]):
            raise ValueError("changed range-only features")
    return observations, (rgb[:, 0], depth[:, 0]), digest(canonical(spec))


def targets(item, obs, original, eye):
    """Evaluator access only. Both frame windows share a first exposure."""
    rgb, depth = original
    a, b = surfaces.noiseless(item, eye, rgb[eye], depth[eye])
    return surfaces.regions(obs.eyes[eye].q, a, b, item.obstacles()[0][-1])


def indices(keep, truth, masks, rng):
    """Use the exact same number of rows for uniform and focused sampling."""
    body = truth > 0.018
    rim = cv.dilate(body.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    valid = np.flatnonzero(keep)

    def draw(region, count):
        locations = np.flatnonzero(keep & region)
        return rng.choice(locations if len(locations) else valid, count)

    uniform = rng.choice(valid, SAMPLES)
    focused = np.concatenate(
        [
            rng.choice(valid, 72),
            draw(body, 24),
            draw(masks["block_top"], 16),
            draw(masks["nearby_table"], 32),
            draw(rim & (np.abs(truth) < 1.0e-6), 32),
        ]
    )
    if focused.shape != uniform.shape:
        raise ValueError("unequal training budget")
    return np.stack([uniform, focused])


def training(part, kernel, pilot):
    """Stratified sampling may use training labels. Evaluation uses every shared ray."""
    if part not in ("fit", "dev"):
        raise ValueError("optimizer partition")
    count = 6 if pilot else SIZES[part]
    rng = np.random.default_rng(33074 + list(SIZES).index(part))
    data = np.empty((count * 2, 2, SAMPLES, O.WIDTH + 1), np.float32)
    clean = np.empty((count * 2, SAMPLES, O.WIDTH + 1), np.float32)
    inputs = []
    for i in range(count):
        item = fixture(part, i, pilot)
        n = 5 if i % 2 == 0 else 9
        pair, original, key = capture(item, n, kernel)
        inputs.append(key)
        for eye in range(2):
            truth, masks = targets(item, pair[0], original, eye)
            loc = indices(pair[0].eyes[eye].keep, truth, masks, rng)
            # Both cameras see either the original or the altered appearance.
            # This assignment is balanced for each exposure budget.
            view = pair[(i // 2) % 2]
            x = view.features(eye, loc.ravel()).reshape(2, SAMPLES, O.WIDTH)
            y = truth.ravel()[loc] * 1000
            index = 2 * i + eye
            data[index, ..., :-1] = x
            data[index, ..., -1] = y
            clean[index, :, :-1] = pair[0].features(eye, loc[1])
            clean[index, :, -1] = y[1]
        if (i + 1) % 24 == 0:
            print(part, i + 1, count, flush=True)
    if (
        not np.isfinite(data).all()
        or not np.isfinite(clean).all()
        or len(set(inputs)) != count
    ):
        raise ValueError("invalid training measurements")
    return dict(
        clean=clean.reshape(-1, O.WIDTH + 1),
        uniform=data[:, 0].reshape(-1, O.WIDTH + 1),
        focused=data[:, 1].reshape(-1, O.WIDTH + 1),
    ), digest(canonical(inputs))
