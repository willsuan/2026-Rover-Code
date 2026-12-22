"""Paired low-light post tests, including negative cases at matching exposure."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import math
from concurrent.futures import ProcessPoolExecutor

import cv2 as cv
import numpy as np

from perception.post_observation import Rejected
from perception.post_prism import observe_prism
from rover_replay.camera import Post, Rig, render
from rover_replay.clock import Stamp
from rover_replay.geometry import Pose
from rover_replay.records import canonical, natural, seal

CASES = (
    "dim",
    "degraded",
    "absent",
    "wrong",
    "pair",
    "mismatch",
    "depth",
    "size",
    "split",
    "offset",
)


def setup(seed):
    cv.setNumThreads(1)
    rng = np.random.default_rng(seed)
    camera = Rig()
    base = Pose(-camera.mount.x, -camera.mount.y, 0.0)
    distance = float(rng.uniform(1.50, 3.0))
    offset = float(rng.uniform(-0.24, 0.24))
    height = float(rng.uniform(0.74, 1.04))
    angle = math.pi + float(rng.uniform(-math.pi / 3, math.pi / 3))
    label = int(rng.integers(1, 3))
    post = Post(distance, -offset, height, angle, label)
    light = float(rng.uniform(0.16, 0.33))
    rows = []
    for case in CASES:
        objects = (post,)
        if case == "wrong":
            objects = (replace(post, marker_id=3),)
        if case in ("pair", "mismatch", "split"):
            objects = (
                replace(post, north=0.265, yaw=math.pi),
                replace(
                    post,
                    north=-0.265,
                    yaw=math.pi,
                    marker_id=3 if case == "mismatch" else label,
                ),
            )
        if case == "size":
            objects = (replace(post, face_m=0.18 if label == 1 else 0.226),)
        im = render(
            camera,
            base,
            objects,
            Stamp(1, 10),
            1,
            rng,
            brightness=light,
            occluded=case == "absent",
            noise_m=0.005 if case == "degraded" else 0.0025,
            range_bias=0.14 if case == "depth" else 0.0,
        )
        if case == "split":
            # One post in direct illumination, an identical second ID in shade.
            lit = render(camera, base, objects, Stamp(1, 10), 1, rng, brightness=0.85)
            image = im.gray.copy()
            image[:, : camera.camera.width // 2] = lit.gray[
                :, : camera.camera.width // 2
            ]
            im = replace(im, gray=image)
        if case == "offset":
            im = replace(im, depth=im.depth - np.float32(0.145))
        if case == "degraded":
            # Mild defocus, a smooth lighting gradient and random depth holes.
            g = cv.GaussianBlur(im.gray, (5, 5), 0.65).astype(float)
            gain = np.linspace(0.60, 1.38, im.camera.width)
            g = np.clip(g * gain + rng.normal(0.0, 1.0, g.shape), 0, 255).astype(
                np.uint8
            )
            z = im.depth.copy()
            z[rng.random(z.shape) < 0.045] = np.nan
            im = replace(im, gray=g, depth=z)
        r = dict(seed=seed, case=case, light=light, marker=label, distance_m=distance)
        for method in ("original", "border"):
            try:
                est = observe_prism(
                    im.gray,
                    im.depth,
                    im.camera,
                    label,
                    0.15,
                    0.2,
                    border=method == "border",
                )
            except Rejected as exc:
                r[method] = dict(accepted=False, reason=str(exc))
            else:
                r[method] = dict(
                    accepted=True,
                    faces=est.faces,
                    error_m=math.dist(
                        est.optical_m, (offset, camera.height_m - height, distance)
                    )
                    if case in ("dim", "degraded")
                    else None,
                )
        rows.append(r)
    return rows


def summarize(rows):
    groups = {}
    failures = 0
    for case in CASES:
        group = [x for x in rows if x["case"] == case]
        report = dict(total=len(group))
        for method in ("original", "border"):
            hits = [x[method]["error_m"] for x in group if x[method]["accepted"]]
            errors = [h for h in hits if h is not None]
            wrong = sum(h is None or h > 0.10 for h in hits)
            failures += wrong if method == "border" else 0
            report[method] = dict(
                accepted=len(hits),
                wrong=wrong,
                p95_m=float(np.percentile(errors, 95)) if errors else None,
            )
        report["gains"] = sum(
            x["border"]["accepted"] and not x["original"]["accepted"] for x in group
        )
        report["losses"] = sum(
            x["original"]["accepted"] and not x["border"]["accepted"] for x in group
        )
        groups[case] = report
    return dict(
        scope="synthetic-dim-prism", opencv=cv.__version__, wrong=failures, cases=groups
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=692351)
    p.add_argument("--scenes", type=int, default=200)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    natural(args.seed, 1, 2**31)
    natural(args.scenes, 1, 5000)
    natural(args.workers, 1, 16)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for results in pool.map(setup, range(args.seed, args.seed + args.scenes)):
            rows.extend(results)
    report = summarize(rows)
    seal(args.output, canonical(dict(**report, rows=rows)) + b"\n")
    print(canonical(report).decode())
    if report["wrong"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
