"""Export a standalone, local map inspection clip from real or procedural stereo."""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import parse
from stereo_odometry import motion
from stereo_odometry.window.source import resolve
from study_io.opencv import serial
from . import cloud, collect, filter, geometry as g, memory, quality, quarry, render


def traverse(root, section, start, frames):
    route = resolve(section)
    if not route.first <= start <= route.last - frames + 1:
        raise ValueError("invalid recording segment")
    for i, t, pair in route.frames(root):
        if i >= start:
            yield i, t, pair, None
            if i == start + frames - 1:
                break


def predict(history, left, models):
    if models is not None:
        result = render.form(history, left, models)
        return (
            result.step,
            result.images["single"],
            result.images["temporal"],
            result.seen_single,
            result.seen,
            result.scale["temporal"],
        )
    step = memory.predict(history, left)
    before = history.pair
    base = memory.single(history, step.pose)
    # Match learned rendering's float interpolation before the shared display
    # rounding step. Integer remapping rounds half-pixel ties differently.
    intensity = left.astype(np.float32)
    first = g.transfer(before.camera, intensity, base, before.right)
    fused = g.transfer(before.camera, intensity, step.right_prior, before.right)
    return step, first[0], fused[0], first[1], fused[1], None


def export(stream, output: Path, metadata, model=None):
    serial()
    cv.setRNGSeed(collect.SEED)
    models, identity = (None, None) if model is None else filter.load(model)
    reliability = None
    if model is not None:
        bundle = parse(model.read_bytes())
        synthetic = bundle.get("domain") == "quarry"
        if synthetic:
            reliability = quality.Model.load(bundle)
        if synthetic != (metadata["kind"] == "procedural"):
            raise ValueError("mapping model domain mismatch")
    output.mkdir(exist_ok=False, parents=True)
    records, surfels = [], []
    history = None
    last_t = t0 = 0
    transform = initial = np.eye(4)
    for index, (i, t, pair, ref) in enumerate(stream):
        camera = pair.camera

        def image(label, data):
            name = f"{label}-{index:04d}.png"
            if not cv.imwrite(str(output / name), data):
                raise OSError("frame export")
            return name

        def fixed(label, data):
            return image(label, np.rint(256 * data).clip(0, 65535).astype(np.uint16))

        stats, diagnostics = {}, {}
        pred = baseline = support = scale = step = None
        if history is None:
            t0 = t
            if ref is not None:
                initial = motion.invert(ref.pose)
        else:
            if not 0 < t - last_t <= collect.GAP_US:
                raise motion.Lost("capture gap")
            step, one, rich, seen_one, seen, spread = predict(
                history, pair.left, models
            )
            if reliability is not None:
                geometry = reliability.image(history.pair, pair.left, step)
                scores = np.rint(geometry.probability * 255).astype(np.uint8)
                diagnostics = dict(
                    geometry_confidence=image("geometry-confidence", scores),
                    projected_disparity=fixed(
                        "projected-disparity", np.where(seen, step.right_prior.d, 0)
                    ),
                    corrected_disparity=fixed(
                        "corrected-disparity", geometry.disparity
                    ),
                )
            pose = step.pose
            transform = transform @ motion.invert(pose.current_from_previous)
            one = np.rint(one).astype(np.uint8)
            rich = np.rint(rich).astype(np.uint8)
            baseline = image("baseline", one)
            pred = image("pred", rich)
            support = image("support", seen.astype(np.uint8) * 255)
            if spread is not None:
                scale = fixed("scale", spread)
            stats = {
                "baseline_mae": float(cv.absdiff(one, pair.right).mean()),
                "pred_mae": float(cv.absdiff(rich, pair.right).mean()),
                "baseline_coverage": float(seen_one.mean()),
                "pred_coverage": float(seen.mean()),
                "tracks": pose.tracks,
                "inliers": pose.inliers,
                "median_px": pose.median_px,
            }
            if reliability is not None and ref is not None:
                gate = geometry.probability >= quality.CUTOFF
                stats["geometry_coverage"] = float(gate.mean())
                if gate.any():
                    correct = quality.good(step.right_prior.d, ref.right_d)
                    stats["geometry_failure"] = float((~correct[gate]).mean())
        history = memory.update(pair, step)
        surfels.append(
            cloud.samples(
                camera,
                pair.left,
                history.measured,
                history.fused,
                transform,
                index,
                None if ref is None else ref.rgb,
            )
        )
        extra = {}
        if ref is not None:
            extra = dict(
                rgb=image("rgb", cv.cvtColor(ref.rgb, cv.COLOR_RGB2BGR)),
                disparity=fixed("disparity", ref.left_d),
                right_disparity=fixed("right-disparity", ref.right_d),
                measured_disparity=fixed("measured-disparity", history.measured.d),
                T_world_left_reference=(initial @ ref.pose).ravel().tolist(),
            )
        records.append(
            dict(
                index=index,
                source_id=i,
                t_s=(t - t0) / 1e6,
                T_world_left=transform.ravel().tolist(),
                left=image("left", pair.left),
                right=image("right", pair.right),
                baseline=baseline,
                pred=pred,
                support=support,
                scale=scale,
                stats=stats,
                **extra,
                **diagnostics,
            )
        )
        last_t = t
        if (index + 1) % 10 == 0:
            print(index + 1, flush=True)
    data = cloud.merge(surfels)
    n = len(cloud.COLUMNS)
    np.ascontiguousarray(data[:, :n], dtype="<f4").tofile(output / "cloud.bin")
    description = dict(
        **metadata,
        width=camera.width,
        height=camera.height,
        fx=camera.f_px,
        fy=camera.f_px,
        cx=camera.cx_px,
        cy=camera.cy_px,
        baseline_m=camera.baseline_m,
        model_sha256=identity,
        renderer="analytic" if models is None else "temporal",
        cloud="cloud.bin",
        stride_f32=n,
        columns=list(cloud.COLUMNS),
        count=len(data),
        fixed_point_scale=256,
        frames=records,
    )
    if data.shape[1] == n + 3:
        description["cloud_rgb"] = "cloud.rgb"
        np.rint(data[:, n:]).clip(0, 255).astype(np.uint8).tofile(output / "cloud.rgb")
    (output / "scene.json").write_text(
        json.dumps(description, indent=2, allow_nan=False) + "\n"
    )
    print(len(data), "surfels")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--quarry", action="store_true")
    src.add_argument("--devon", type=Path)
    p.add_argument("--section", type=int, default=21)
    p.add_argument("--start", type=int, default=48390)
    p.add_argument("--frames", type=int)
    p.add_argument("--model", type=Path)
    a = p.parse_args()
    n = a.frames if a.frames is not None else (84 if a.quarry else 48)
    if not 2 <= n <= 120:
        p.error("clip length must be 2 to 120")
    if a.quarry:
        stream = quarry.frames(quarry.DEMO, n)
        metadata = dict(
            kind="procedural",
            dataset="Procedural rock valley",
            seed=quarry.DEMO,
            usage="Original simulation. Camera motion is a prescribed dolly.",
        )
    else:
        stream = traverse(a.devon, a.section, a.start, n)
        metadata = dict(
            kind="research",
            dataset="Devon Island pushcart, University of Toronto",
            section=a.section,
            usage="Local research review only. Do not redistribute the imagery.",
        )
    export(stream, a.output, metadata, a.model)


if __name__ == "__main__":
    main()
