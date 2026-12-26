"""Export a shareable, synchronized procedural camera comparison on the demo seed."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, seal
from stereo_odometry.motion import invert
from .. import collect, memory, quality, quarry, render
from . import ARMS, ENVIRONMENTS, compare, fit, inference, scenes


def save(output, label, pixels):
    if pixels.ndim == 3:
        pixels = cv.cvtColor(pixels, cv.COLOR_RGB2BGR)
    if pixels.dtype not in (np.uint8, np.uint16):
        raise ValueError("integer PNG expected")
    ok, encoded = cv.imencode(".png", pixels)
    if not ok:
        raise ValueError("image encoding failed")
    name = label + ".png"
    seal(output / name, encoded.tobytes())
    return name


def disparity(a):
    return np.rint(np.clip(a * 256, 0, 65535)).astype(np.uint16)


def grayscale(a):
    return np.rint(np.clip(a, 0, 255)).astype(np.uint8)


def predictions(prefix, output, result, history, pair, truth):
    measured = compare.scores(result, history.pair.right, pair.right, truth)
    row = dict(status=measured["status"], stats=measured)
    if result.observation.refusal:
        row["fallback"] = save(output, prefix + "carry", history.pair.right)
        return row
    features = result.observation.features
    ids = features.indices
    d = features.data[:, quality.D]

    def raster(values):
        return render.image_like(np.zeros_like(pair.left), ids, values)

    row["support"] = save(output, prefix + "support", grayscale(raster(255)))
    row["projected_disparity"] = save(
        output, prefix + "projected", disparity(raster(d))
    )
    bad = ~quality.good(d, truth.ravel()[ids])
    row["failure"] = save(output, prefix + "failure", grayscale(raster(255 * bad)))
    row["baseline"] = save(output, prefix + "baseline", grayscale(result.baseline))
    row["models"] = {}
    for arm in ARMS:
        item = result.estimates[arm]
        score = item.geometry.probability
        stem = prefix + arm + "-"
        row["models"][arm] = dict(
            pred=save(output, stem + "pred", grayscale(item.image)),
            geometry_confidence=save(
                output, stem + "score", grayscale(raster(255 * score))
            ),
            accepted=save(
                output,
                stem + "accepted",
                grayscale(raster(255 * (score >= quality.CUTOFF))),
            ),
        )
    return row


def export(output, frames, models=None, key=None):
    output.mkdir(parents=True, exist_ok=False)
    histories = {}
    records = []
    for index, frame in enumerate(frames):
        if frame.weather.seed != quarry.DEMO or frame.index != index:
            raise ValueError("demonstration site and time order required")
        if index == 0:
            camera = frame.camera
            origin = invert(frame.pose)
        prefix = f"{index:03d}-"
        entry = dict(
            index=index,
            t_s=index / 5,
            T_world_left_reference=(origin @ frame.pose).ravel().tolist(),
            disparity=save(output, prefix + "d-left", disparity(frame.left.disparity)),
            right_disparity=save(
                output, prefix + "d-right", disparity(frame.right.disparity)
            ),
            conditions={},
        )
        for environment in ENVIRONMENTS:
            stream = frame.capture(environment)
            pair = stream.pair
            stem = prefix + environment + "-"
            row = dict(
                rgb=save(output, stem + "rgb", stream.color),
                left=save(output, stem + "left", pair.left),
                right=save(output, stem + "right", pair.right),
            )
            if models is not None:
                step = None
                if index:
                    history = histories[environment]
                    result = inference.predict(history, pair.left, models, index)
                    row.update(
                        predictions(
                            stem, output, result, history, pair, frame.right.disparity
                        )
                    )
                    step = result.observation.step
                else:
                    row["status"] = "start"
                histories[environment] = memory.update(pair, step)
            entry["conditions"][environment] = row
        records.append(entry)
        print("frame", index, flush=True)
    if len(records) < 2:
        raise ValueError("empty demonstration")
    info = dict(
        schema="stereo_mapping.augmentation.v1",
        kind="procedural",
        seed=quarry.DEMO,
        model=key,
        width=camera.width,
        height=camera.height,
        fx=camera.f_px,
        fy=camera.f_px,
        cx=camera.cx_px,
        cy=camera.cy_px,
        baseline_m=camera.baseline_m,
        fixed_point_scale=256,
        frames=records,
    )
    seal(output / "scene.json", canonical(info))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--model", type=Path, help="directory containing the three fitted arms"
    )
    args = parser.parse_args()
    fit.checks()
    cv.setRNGSeed(collect.SEED)
    models, key = fit.load(args.model) if args.model else (None, None)
    field = quarry.terrain(quarry.DEMO)
    frames = scenes.sequence(field, quarry.DEMO, 0, test=True, count=24)
    export(args.output, frames, models, key)


if __name__ == "__main__":
    main()
