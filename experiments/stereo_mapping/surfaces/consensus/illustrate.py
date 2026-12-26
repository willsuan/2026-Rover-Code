"""Reproduce the six earlier diagnostic views with independent source votes."""

from argparse import ArgumentParser
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from ... import quality, quarry
from .. import illustrate, scan
from . import compare, fit, observations

DISPLAY = ("median", "guarded", "front", "robust", "learned")


def verify(scene, prior, maps):
    info = parse((scene / "scene.json").read_bytes())
    raw = (prior / "surfaces.json").read_bytes()
    surfaces = parse(raw)
    cloud = maps.coarse.points.astype("<f4", copy=False).tobytes()
    if (
        any(
            item["kind"] != "procedural"
            or item["seed"] != quarry.DEMO
            or item["count"] != len(maps.coarse.points)
            for item in (info, surfaces)
        )
        or len(info["frames"]) != 84
        or surfaces["fixed_point_scale"] != 256
        or (scene / "cloud.bin").read_bytes() != cloud
        or surfaces["cloud_sha256"] != digest(cloud)
        or surfaces["color_sha256"] != digest((scene / "cloud.rgb").read_bytes())
    ):
        raise ValueError("expected matching 84-view demonstration")
    return surfaces, digest(raw)


def source_colors(colors, result, original):
    """Display color of closest source hit in disparity, never query reference RGB."""
    ev = result.evidence
    sites = result.sites.indices
    rows = np.searchsorted(ev.indices, sites)
    z = ev.values[rows]
    delta = np.abs(z - result.estimates["learned"][:, None])
    frame = np.argmin(np.where(z > 0, delta, np.inf), axis=1)
    sample = ev.samples[rows, frame]
    if np.any(sample < 0):
        raise ValueError("no source for refined pixel")
    rgb = original.copy()
    for index, source in enumerate(colors):
        selected = frame == index
        rgb.reshape(-1, 3)[sites[selected]] = source[sample[selected]]
    return rgb


def fixed(d):
    return np.rint(d * 256).clip(0, 65535).astype(np.uint16)


def example(output, prior, prev, maps, q, field, models):
    if q.index != prev["index"]:
        raise ValueError("different illustration camera")
    result = compare.forecast(maps, q.camera_from_map, models)
    hit = result.coarse.support
    prefix = f"{q.index:03d}-"

    def read(key):
        name = prefix + key + ".png"
        if prev["files"][key] != name:
            raise ValueError("different projection files")
        data = cv.imread(str(prior / name), cv.IMREAD_UNCHANGED)
        if data is None:
            raise ValueError("missing projection raster")
        return data

    raster = dict(eligible=np.zeros_like(hit), votes=np.zeros(hit.shape, np.uint8))
    raster["eligible"].ravel()[result.sites.indices] = True
    raster["votes"].ravel()[result.evidence.indices] = np.count_nonzero(
        result.evidence.values, axis=1
    )
    original = cv.cvtColor(read("render_rgb"), cv.COLOR_BGR2RGB)
    raster["source_rgb"] = source_colors(maps.color, result, original)
    estimates = {k: result.image(k) for k in DISPLAY}
    _, truth = quarry.picture(field, quarry.CAMERA, q.pose)
    coarse = result.coarse.disparity
    for name, expected in (
        ("support", hit.astype(np.uint8) * 255),
        ("disparity", fixed(coarse)),
        ("reference_disparity", fixed(truth)),
        ("failure", (hit & ~quality.good(coarse, truth)).astype(np.uint8) * 255),
    ):
        if not np.array_equal(read(name), expected):
            raise ValueError("prior geometry differs")
    for method, depth in estimates.items():
        raster[method + "_disparity"] = fixed(depth)
        raster[method + "_failure"] = hit & ~quality.good(depth, truth)
    files = {
        k: illustrate.image(output, prefix, k, value) for k, value in raster.items()
    }
    stats = compare.measure(result, truth)
    print(
        "view",
        q.index,
        "hits",
        stats["hits"],
        "refinable",
        stats["eligible"],
        flush=True,
    )
    return dict(index=q.index, files=files, stats=stats)


def export(directory, scene, prior, output):
    models, key = fit.load(directory)
    maps, poses = observations.reconstruct(quarry.DEMO, 84, color=True)
    surfaces, source = verify(scene, prior, maps)
    output.mkdir(parents=True, exist_ok=False)
    field = quarry.terrain(quarry.DEMO)
    rows = [
        example(output, prior, prev, maps, q, field, models)
        for q, prev in zip(scan.requested(poses), surfaces["queries"], strict=True)
    ]
    info = dict(
        kind="procedural",
        purpose="Retrospective development views, excluded from evaluation",
        seed=quarry.DEMO,
        cloud_sha256=surfaces["cloud_sha256"],
        surfaces_sha256=source,
        model_sha256=key,
        fixed_point_scale=256,
        queries=rows,
    )
    seal(output / "consensus.json", canonical(info))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="close-view model directory")
    parser.add_argument("scene", type=Path, help="84-frame procedural map")
    parser.add_argument("prior", type=Path, help="six original surface examples")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.directory, args.scene, args.prior, args.output)


if __name__ == "__main__":
    main()
