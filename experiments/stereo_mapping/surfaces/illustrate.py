"""Write scores in original cloud order and six labeled novel-view examples."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_odometry.motion import invert
from study_io.opencv import serial
from .. import cloud, quality, quarry
from . import compare, fit, scan


def verify_source(scene, surface):
    info = parse((scene / "scene.json").read_bytes())
    if (
        info.get("kind") != "procedural"
        or info.get("seed") != quarry.DEMO
        or info.get("columns") != list(cloud.COLUMNS)
        or info.get("count") != len(surface.points)
        or info.get("cloud") != "cloud.bin"
        or info.get("cloud_rgb") != "cloud.rgb"
        or len(info.get("frames", [])) != 84
    ):
        raise ValueError("expected full procedural demonstration")
    cloud_bytes = surface.points.astype("<f4", copy=False).tobytes()
    colors = surface.color.tobytes()
    if (scene / "cloud.bin").read_bytes() != cloud_bytes or (
        scene / "cloud.rgb"
    ).read_bytes() != colors:
        raise ValueError("cloud differs from the reconstructed demonstration")
    return dict(cloud_sha256=digest(cloud_bytes), color_sha256=digest(colors))


def image(output, prefix, name, pixels):
    if pixels.ndim == 3:
        pixels = cv.cvtColor(pixels, cv.COLOR_RGB2BGR)
    if pixels.dtype == bool:
        pixels = pixels.astype(np.uint8) * 255
    if pixels.dtype not in (np.uint8, np.uint16):
        raise ValueError("integer raster required")
    ok, encoded = cv.imencode(".png", pixels)
    if not ok:
        raise ValueError("surface image encoding")
    file = prefix + name + ".png"
    seal(output / file, encoded.tobytes())
    return file


def example(output, query, mapped, surface, field, reference, trust, selected):
    masks, probability = compare.gates(mapped, trust, selected)
    hit = mapped.support

    def mask(name):
        accepted = np.zeros_like(hit)
        accepted[hit] = masks[name]
        return accepted

    color, truth = quarry.picture(field, quarry.CAMERA, query.pose)
    hidden = scan.unseen(truth, reference, query.pose)
    failed = hit & ~quality.good(mapped.disparity, truth)

    def fixed(values):
        return np.rint(values * 256).clip(0, 65535).astype(np.uint16)

    arrays = dict(
        reference_rgb=color,
        render_rgb=mapped.image(surface.color),
        reference_disparity=fixed(truth),
        disparity=fixed(mapped.disparity),
        support=hit,
        unseen=hidden,
        failure=failed,
        raw70=mask("raw"),
        vote70=mask("vote"),
        learned70=mask(selected),
        raw30=mask("raw30"),
        learned95=mask("selected95"),
        score=np.rint(255 * mapped.image(trust[selected])).astype(np.uint8),
    )
    prefix = f"{query.index:03d}-"
    files = {
        name: image(output, prefix, name, pixels) for name, pixels in arrays.items()
    }
    stats = compare.counts(mapped, masks, probability, truth, hidden)
    return dict(
        index=query.index,
        offset_m=query.offset,
        T_world_left_reference=invert(query.camera_from_map).ravel().tolist(),
        files=files,
        stats=stats,
    )


def export(models, selected, key, scene, output):
    output.mkdir(parents=True, exist_ok=False)
    surface, reference = scan.reconstruct(
        quarry.DEMO, labels=True, count=84, color=True
    )
    identity = verify_source(scene, surface)
    trust = compare.confidence(surface, models)
    for name, values in (("score", trust[selected]), ("vote", trust["vote"])):
        seal(output / (name + ".f32"), values.astype("<f4").tobytes())
    field = quarry.terrain(quarry.DEMO)
    examples = []
    for query in scan.requested(reference.poses):
        mapped = scan.render(surface, query.camera_from_map)
        examples.append(
            example(output, query, mapped, surface, field, reference, trust, selected)
        )
    camera = quarry.CAMERA
    info = dict(
        kind="procedural",
        purpose="Retrospective novel-view illustration",
        seed=quarry.DEMO,
        count=len(surface.points),
        model_sha256=key,
        selected=selected,
        score="score.f32",
        vote="vote.f32",
        queries=examples,
        **identity,
        width=camera.width,
        height=camera.height,
        fx=camera.f_px,
        fy=camera.f_px,
        cx=camera.cx_px,
        cy=camera.cy_px,
        baseline_m=camera.baseline_m,
        fixed_point_scale=256,
    )
    seal(output / "surfaces.json", canonical(info))
    print(info["count"], "disks", identity, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="surface model directory")
    parser.add_argument("scene", type=Path, help="84-frame procedural map directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    serial()
    export(*fit.load(args.directory), args.scene, args.output)


if __name__ == "__main__":
    main()
