"""Additional per-view confidence overlays for the existing procedural illustration."""

from argparse import ArgumentParser
from pathlib import Path

import cv2 as cv
import numpy as np
from rover_replay.records import canonical, digest, parse, seal

from ... import quality, quarry
from .. import illustrate as disk, scan
from . import compare, fit, projection


def export(study, scene, output):
    models, key = fit.load(study)
    base = study / "demo"
    raw = (base / "surfaces.json").read_bytes()
    source = parse(raw)
    if source["kind"] != "procedural" or source["seed"] != quarry.DEMO:
        raise ValueError("procedural illustration required")
    surface, reference = scan.reconstruct(
        quarry.DEMO, labels=True, count=84, color=True
    )
    identity = disk.verify_source(scene, surface)
    prepared = projection.prepare(surface, models)
    if (
        any(source[k] != v for k, v in identity.items())
        or source["count"] != len(surface.points)
        or source["model_sha256"] != digest((study / "model.json").read_bytes())
        or (base / "score.f32").read_bytes() != prepared.prior.astype("<f4").tobytes()
    ):
        raise ValueError("disk score source differs")
    output.mkdir(parents=True, exist_ok=False)
    terrain = quarry.terrain(quarry.DEMO)
    rows = []
    for query, old in zip(
        scan.requested(reference.poses), source["queries"], strict=True
    ):
        view = projection.predict_view(
            prepared, query.camera_from_map, quarry.CAMERA, models["view"]
        )
        if query.index != old["index"] or view is None:
            raise ValueError("changed view schedule")
        hit = view.mapped.support

        def mask(name):
            result = np.zeros_like(hit)
            result[hit] = view.masks[name]
            return result

        _, truth = quarry.picture(terrain, quarry.CAMERA, query.pose)
        hidden = scan.unseen(truth, reference, query.pose)
        checks = dict(
            support=hit,
            unseen=hidden,
            failure=hit & ~quality.good(view.mapped.disparity, truth),
            learned70=mask("prior"),
            learned95=mask("prior95"),
        )
        for name, value in checks.items():
            leaf = old["files"][name]
            if Path(leaf).name != leaf:
                raise ValueError("unexpected illustration path")
            previous = cv.imread(str(base / leaf), cv.IMREAD_UNCHANGED)
            if not np.array_equal(previous, value.astype(np.uint8) * 255):
                raise ValueError("existing illustration differs")
        score = np.zeros(hit.shape, np.uint8)
        score[hit] = np.rint(255 * view.scores["view"]).astype(np.uint8)
        maps = dict(
            score=score,
            view70=mask("view"),
            view95=mask("view95"),
            retrained70=mask("retrained"),
            penalty70=mask("penalty"),
        )
        files = {
            name: disk.image(output, f"{query.index:03d}-", name, pixels)
            for name, pixels in maps.items()
        }
        rows.append(
            dict(
                index=query.index,
                files=files,
                stats=compare.measure(view, truth, hidden),
            )
        )
    report = dict(
        kind="procedural",
        seed=quarry.DEMO,
        purpose="Additional view-specific overlays on the retrospective reconstruction",
        model_sha256=key,
        surfaces_sha256=digest(raw),
        **identity,
        queries=rows,
    )
    seal(output / "views.json", canonical(report))
    print("views", len(rows), "model", key, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.study, args.scene, args.output)


if __name__ == "__main__":
    main()
