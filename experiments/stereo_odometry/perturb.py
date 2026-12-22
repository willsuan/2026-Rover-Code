"""Controlled stereo motion errors for solver comparisons."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from stereo_quality.data import Stereo
from .motion import bearings, transform, apply, project, solve, Lost
from .sparse import Tracks


CAM = Stereo(512, 384, 400.0, 256.0, 192.0, 0.0, 0.12, 96)


def synthetic(seed=849, noise=0.0, n=210):
    rng = np.random.default_rng(seed)
    p = rng.uniform([52.0, 36.0], [452.0, 345.0], size=(n, 2))
    xyz = bearings(CAM, p) * rng.uniform(1.4, 8.6, (n, 1))
    pose = transform(
        cv.Rodrigues(np.array([0.012, -0.024, 0.007]))[0], [-0.03, 0.012, -0.18]
    )
    q = apply(pose, xyz)
    expected = project(CAM, q)
    d = CAM.f_px * CAM.baseline_m / xyz[:, 2]
    e = CAM.f_px * CAM.baseline_m / q[:, 2]

    def perturb(a):
        return a + rng.normal(0, noise, a.shape)

    return Tracks(p, perturb(expected), perturb(d), perturb(e), np.zeros(n)), pose


def evaluate(seed, count):
    if not 1 <= count <= 5000:
        raise ValueError("count")
    cv.setNumThreads(1)
    rows = []
    for variant in ("noise", "moderate", "bias"):
        for i in range(count):
            data, reference = synthetic(seed + i, 0.23)
            if variant == "moderate":
                data.next_left[:30] += [1.2, 0.8]
                data.disparity[35:55] += 2.3
            if variant == "bias":
                data.next_disparity[:] += 0.25
            row = dict(variant=variant, seed=seed + i)
            for method in ("pnp", "stereo"):
                try:
                    pose = solve(CAM, data, method)
                    error = pose.previous_from_current @ reference
                    row[method] = dict(
                        translation_m=float(np.linalg.norm(error[:3, 3])),
                        rotation_rad=float(
                            np.linalg.norm(cv.Rodrigues(error[:3, :3])[0])
                        ),
                    )
                except Lost as exc:
                    row[method] = dict(reason=str(exc))
            rows.append(row)
    return dict(
        scope="synthetic-stereo-increments",
        seed=seed,
        count=count,
        opencv=cv.__version__,
        numpy=np.__version__,
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=81031)
    p.add_argument("--count", type=int, default=180)
    a = p.parse_args()
    result = evaluate(a.seed, a.count)
    with a.output.open("x") as f:
        json.dump(result, f, allow_nan=False, sort_keys=True, separators=(",", ":"))
        f.write("\n")
