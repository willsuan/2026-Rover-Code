"""Overlay the frozen visibility comparison on the original development display."""

from argparse import ArgumentParser
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from ... import quality, quarry
from .. import illustrate, scan
from ..consensus.illustrate import fixed
from . import TRACE, compare, fit, survey


def matched(folder, record, name, index, array):
    expected = f"{index:03d}-{name}.png"
    if record["files"][name] != expected:
        raise ValueError("different example filenames")
    data = cv.imread(str(folder / expected), cv.IMREAD_UNCHANGED)
    if data is None or data.dtype != array.dtype or not np.array_equal(data, array):
        raise ValueError("different example raster")


def byte(x):
    return np.rint(255 * np.clip(x, 0, 1)).astype(np.uint8)


def export(study, output):
    previous, depth, models, key = fit.load(study)
    original = study / "demo"
    coarse_bytes = (original / "surfaces.json").read_bytes()
    source = parse(coarse_bytes)
    baseline = study / "consensus" / "demo"
    earlier = (baseline / "consensus.json").read_bytes()
    info = parse(earlier)
    scene, ref = survey.reconstruct(
        quarry.DEMO, previous["prior"], labels=True, count=84
    )
    if (
        info["seed"] != quarry.DEMO
        or info["kind"] != "procedural"
        or info["surfaces_sha256"] != digest(coarse_bytes)
        or info["model_sha256"]
        != digest((study / "consensus" / "model.json").read_bytes())
        or info["cloud_sha256"]
        != digest(scene.maps.coarse.points.astype("<f4").tobytes())
    ):
        raise ValueError("different demonstration")
    output.mkdir(parents=True, exist_ok=False)
    field = quarry.terrain(quarry.DEMO)
    rows = []
    for q, prior, close in zip(
        scan.requested(ref.poses), source["queries"], info["queries"], strict=True
    ):
        if not q.index == prior["index"] == close["index"]:
            raise ValueError("different camera")
        result = compare.forecast(scene, q.camera_from_map, previous, depth, models)
        if result is None:
            raise ValueError("no close candidates")
        hit = result.scene
        ids = hit.indices
        draw = hit.raster
        arrays = dict(candidates=draw(np.ones(len(ids), bool)))
        for name in ("view", "frames", "endpoint", "path"):
            arrays[name + "_score"] = draw(byte(result.scores[name]))
            for level, mask in result.masks[name].items():
                arrays[name + "_" + level] = draw(mask)
        for name in ("minimum", "average", "unknown", "blocked", "crossings"):
            values = hit.measures[:, TRACE.index(name)]
            if name in ("minimum", "average", "crossings"):
                values = values / 84
            arrays[name] = draw(byte(values))
        arrays["corrected_disparity"] = draw(fixed(hit.estimates["corrected"]))
        # Reveal truth only after freezing all masks and depth estimates.
        _, truth = quarry.picture(field, quarry.CAMERA, q.pose)
        unseen = scan.unseen(truth, ref, q.pose)
        stats = compare.measure(result, truth, unseen)
        mapped = scan.render(scene.maps.coarse, q.camera_from_map)
        matched(original, prior, "disparity", q.index, fixed(mapped.disparity))
        matched(original, prior, "reference_disparity", q.index, fixed(truth))
        matched(original, prior, "unseen", q.index, byte(unseen))
        for name in ("robust", "learned"):
            d = mapped.disparity.copy()
            d.ravel()[ids] = hit.estimates[name]
            matched(baseline, close, name + "_disparity", q.index, fixed(d))
            mask = mapped.support & ~quality.good(d, truth)
            matched(baseline, close, name + "_failure", q.index, byte(mask))
        actual = truth.ravel()[ids]
        for name in ("robust", "corrected"):
            arrays[name + "_wrong"] = draw(~quality.good(hit.estimates[name], actual))
        prefix = f"{q.index:03d}-"
        files = {k: illustrate.image(output, prefix, k, v) for k, v in arrays.items()}
        rows.append(dict(index=q.index, files=files, stats=stats))
        print(
            "camera",
            q.index,
            len(ids),
            "candidates",
            stats["rankings"]["path"]["t95"],
            flush=True,
        )
    doc = dict(
        kind="procedural",
        purpose="Retrospective development views only",
        seed=quarry.DEMO,
        model_sha256=key,
        consensus_sha256=digest(earlier),
        surfaces_sha256=info["surfaces_sha256"],
        cloud_sha256=info["cloud_sha256"],
        fixed_point_scale=256,
        queries=rows,
    )
    seal(output / "visibility.json", canonical(doc))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.study, args.output)


if __name__ == "__main__":
    main()
