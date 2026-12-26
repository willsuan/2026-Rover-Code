"""Export matched synthetic table heights and an explicit low-block reference."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv
import numpy as np
from active_grasp import bundles, calibrate, demo
from grasp_revisit import recording as R, trial as T
from near_surface import archive as earlier
from rover_replay.records import canonical, digest

from . import data, models as M

LEVELS = [-5.0, 0.0, 4.0, 8.0, 13.0]
COLORS = [[29, 21, 60], [35, 78, 105], [23, 165, 181], [253, 207, 93], [243, 90, 55]]
MISSING = [8, 12, 19]


def heat(mm):
    scale = np.asarray(COLORS, float)
    rgb = np.stack([np.interp(mm, LEVELS, y) for y in scale.T], axis=2)
    rgb[~np.isfinite(mm)] = MISSING
    return np.rint(rgb).astype(np.uint8)


def estimates(obs, eye, predictor):
    camera = obs.eyes[eye]
    flat = np.flatnonzero(camera.keep)
    fields = obs.features(eye, flat)
    height, score = predictor(fields)
    image = np.full(camera.keep.shape, np.nan, np.float32)
    image.ravel()[flat] = height
    mm = {
        k: np.where(camera.keep, camera.mm[k], np.nan)
        for k in ("temporal", "joint", "learned")
    }
    return dict(**mm, paired=image), score


def region(mask):
    if not mask.any():
        return None
    y, x = np.nonzero(mask)
    u, w = [int(np.rint(s.mean())) for s in (x, y)]
    left, top = [int(np.clip(s - 12, 0, 135)) for s in (u, w)]
    return [left, top, 25, 25]


def publish(item, b, predictors, identity, condition, output, verify):
    candidates, original, key = data.capture(item, 9, b.model)
    obs = candidates[data.CONDITIONS.index(condition)]
    predictions = [estimates(obs, i, predictors["paired"]) for i in range(2)]
    spec, rgb, z = calibrate.unpack(item)
    if digest(canonical(spec)) != key or not np.array_equal(
        original[1], z[:, 0], equal_nan=True
    ):
        raise ValueError("changed observed input")
    if condition == "pattern":
        rgb = earlier.pattern(rgb, item.seed)
    views = []
    for i, (values, scores) in enumerate(predictions):
        truth, masks = data.targets(item, obs, original, i)
        truth *= 1000
        camera = obs.eyes[i]
        rect = region(masks["block_top"])
        files = {}

        def save(name, image):
            ok, encoded = cv.imencode(".png", image[..., ::-1])
            if not ok:
                raise ValueError("encoding failed")
            file = f"camera-{i}-{name}.png"
            files[name] = dict(
                file=file, sha256=R.save(output / file, encoded.tobytes(), verify)
            )

        save("rgb", rgb[i, -1])
        save("reference", heat(truth))
        for k, y in values.items():
            save(k, heat(y))
        records = []
        if rect:
            left, top, width, height = rect
            rows, columns = np.nonzero(camera.keep)
            chosen = (
                (columns >= left)
                & (columns < left + width)
                & (rows >= top)
                & (rows < top + height)
            )
            for j in np.flatnonzero(chosen):
                y, x = rows[j], columns[j]
                records.append(
                    [
                        int(x),
                        int(y),
                        float(truth[y, x]),
                        *(float(v[y, x]) for v in values.values()),
                        float(scores[j]),
                    ]
                )
        rig = T.scene.calibration(item.seed, item.style, look=T.head_data.LOOKS[i])
        top_pixels = np.argwhere(masks["block_top"])[:, ::-1]
        views.append(
            dict(
                focal_px=T.scene.F,
                rotation=rig.rotation.tolist(),
                translation_m=rig.translation.tolist(),
                rect_xywh=rect,
                top_pixels=top_pixels.tolist(),
                files=files,
                samples=records,
            )
        )
    doc = dict(
        format="synthetic-obstacle-heights-v1",
        scope="synthetic",
        approval=False,
        seed=item.seed,
        condition=condition,
        model=identity,
        source=key,
        palette=dict(mm=LEVELS, rgb=COLORS, missing=MISSING),
        columns=[
            "u",
            "v",
            "reference_mm",
            "temporal_mm",
            "joint_mm",
            "learned_mm",
            "paired_mm",
            "paired_logit",
        ],
        views=views,
        **demo.frame(item),
    )
    return R.save(output / "example.json", canonical(doc) + b"\n", verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--condition", choices=data.CONDITIONS, default="nominal")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    b = bundles.load()
    cv.setNumThreads(0)
    predictors, key = M.load(a.weights, a.pilot)
    item = data.fixture("small", a.index, a.pilot)
    print(publish(item, b, predictors, key, a.condition, a.output, a.verify))


if __name__ == "__main__":
    main()
