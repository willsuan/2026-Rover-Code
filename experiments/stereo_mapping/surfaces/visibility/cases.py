"""Replay the largest gain and largest loss against frame-only evidence."""

from argparse import ArgumentParser
from itertools import islice
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_odometry.motion import invert

from ... import demo, quality, quarry
from .. import illustrate, scan
from ..consensus import COUNT, queries
from ..consensus.illustrate import fixed
from . import TEST, compare, fit, profiles, survey
from .illustrate import byte


def select(sites):
    """Post-evaluation examples chosen by difference in 30%-quota error rate."""
    trials = []
    for seed, site in sorted(sites.items()):
        for row in site["queries"]:
            frame, path = [row["rankings"][name]["p30"] for name in ("frames", "path")]
            if frame["kept"] != path["kept"] or not frame["kept"]:
                raise ValueError("unmatched camera quotas")
            gain = (frame["wrong"] - path["wrong"]) / frame["kept"]
            trials.append((gain, seed, row["index"]))
    if len(trials) < 2:
        raise ValueError("too few usable cameras")
    return dict(high=max(trials), low=min(trials))


def replay(scene, ref, request, field, previous, depth, models, expected, folder):
    result = compare.forecast(scene, request.camera_from_map, previous, depth, models)
    color, truth = quarry.picture(field, quarry.CAMERA, request.pose)
    unseen = scan.unseen(truth, ref, request.pose)
    record = compare.measure(result, truth, unseen)
    if dict(index=request.index, **record) != expected:
        raise ValueError("replay differs from recorded evaluation")
    mapped = scan.render(scene.maps.coarse, request.camera_from_map)
    hits = result.scene
    ids = hits.indices
    draw = hits.raster
    arrays = dict(
        reference_rgb=color,
        reference_disparity=fixed(truth),
        unseen=unseen,
        support=mapped.support,
        render_gray=byte(mapped.image(scene.maps.coarse.points[:, 3]) / 255),
        candidates=draw(np.ones(len(ids), bool)),
    )
    for name, estimate in hits.estimates.items():
        arrays[name + "_disparity"] = draw(fixed(estimate))
        arrays[name + "_wrong"] = draw(~quality.good(estimate, truth.ravel()[ids]))
    for name in ("view", "frames", "endpoint", "path"):
        arrays[name + "_score"] = draw(byte(result.scores[name]))
        for level, values in result.masks[name].items():
            arrays[name + "_" + level] = draw(values)
    checks = profiles.describe(scene, result, request, truth, unseen)
    folder.mkdir()
    files = {k: illustrate.image(folder, "", k, pixels) for k, pixels in arrays.items()}
    images = {k: digest((folder / name).read_bytes()) for k, name in files.items()}
    return dict(
        T_world_query=invert(request.camera_from_map).ravel().tolist(),
        files=files,
        images_sha256=images,
        stats=record,
        profiles=checks,
    )


def color_scene(output, seed, expected):
    folder = output / f"source-{seed}"
    # Keep the original trajectory spacing. Changing the total simulated
    # frame count would change the step size before the clip ended.
    demo.export(
        islice(quarry.frames(seed), COUNT),
        folder,
        dict(
            kind="procedural",
            dataset="Procedural rock valley",
            seed=seed,
            usage="Retrospective map of a prescribed simulated trajectory.",
        ),
    )
    raw = (folder / "scene.json").read_bytes()
    if digest((folder / "cloud.bin").read_bytes()) != expected:
        raise ValueError("different reconstructed cloud")
    return dict(
        scene=folder.name + "/scene.json",
        scene_sha256=digest(raw),
        rgb_sha256=digest((folder / "cloud.rgb").read_bytes()),
    )


def run(study, output, scenes):
    checked = compare.validate(study)
    folder = study / "visibility"
    previous, depth, models, key = fit.load(study)
    sites = {seed: parse((folder / f"site-{seed}.json").read_bytes()) for seed in TEST}
    output.mkdir(parents=True, exist_ok=False)
    chosen = select(sites)
    camera = quarry.CAMERA
    sources, examples = {}, {}
    for seed in sorted({value[1] for value in chosen.values()}):
        scene, ref = survey.reconstruct(seed, previous["prior"], labels=True)
        field = quarry.terrain(seed)
        poses = {q.index: q for q in queries.requested(field, ref.poses[0])}
        expected = {q["index"]: q for q in sites[seed]["queries"]}
        uid = digest(scene.maps.coarse.points.astype("<f4").tobytes())
        origins = np.stack([invert(p) for p in scene.measured_from_map])
        sources[str(seed)] = dict(
            cloud_sha256=uid, T_world_left=origins.reshape(COUNT, 16).tolist()
        )
        for label, (gain, at, index) in chosen.items():
            if at != seed:
                continue
            record = replay(
                scene,
                ref,
                poses[index],
                field,
                previous,
                depth,
                models,
                expected[index],
                output / label,
            )
            examples[label] = dict(seed=seed, index=index, gain=gain, **record)
            print(
                label,
                seed,
                index,
                gain,
                list(record["profiles"]["examples"]),
                flush=True,
            )
        del scene, ref
        if scenes:
            sources[str(seed)].update(color_scene(output, seed, uid))
    doc = dict(
        kind="procedural",
        purpose="Post-evaluation contrasts, selected by measured outcome",
        model_sha256=key,
        decision_sha256=digest(canonical(checked)),
        sources=sources,
        width=camera.width,
        height=camera.height,
        fx=camera.f_px,
        fy=camera.f_px,
        baseline_m=camera.baseline_m,
        cx=camera.cx_px,
        cy=camera.cy_px,
        fixed_point_scale=256,
        examples=examples,
    )
    seal(output / "cases.json", canonical(doc))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--scenes",
        action="store_true",
        help="also export full source clips and color clouds",
    )
    args = parser.parse_args()
    run(args.study, args.output, args.scenes)


if __name__ == "__main__":
    main()
