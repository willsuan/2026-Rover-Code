"""Matched single-exposure tests of two stationary prism observers."""

from __future__ import annotations

from collections import Counter
import argparse
import math
from pathlib import Path

import cv2 as cv
import mujoco as mj
import numpy as np

from perception import post_prism, post_fit, post_observation
from rover_replay import camera, clock, horizon, mount, virtual_survey
from rover_replay.records import canonical, natural, digest, seal

from . import optics

SEED = 895843
DEV = 161309
CASES = (
    "ordinary",
    "tilt",
    "wrong",
    "repeat",
    "other",
    "long",
    "short",
    "small",
    "large",
    "stripe",
    "drift",
)
NEGATIVES = CASES[2:-1]
METHODS = {"classic": post_prism.observe_prism, "rigid": post_fit.observe}
SENSORS = ("wide", "crop")


def snapshot(seed, i, lens, *, stress=False):
    """Draw a coordinate, an attitude and a post, shared by both observers."""
    rng = np.random.default_rng([seed, 1483, i])
    # Roll/pitch about a fixed world heading. Position scoring includes
    # estimated gravity and lever arm, with no horizontal odometry error.
    limit = 0.145 if stress else 0.035
    angles = rng.uniform(-1.0, 1.0, 2) * limit
    cr, sr = math.cos(0.5 * angles[0]), math.sin(0.5 * angles[0])
    cp, sp = math.cos(0.5 * angles[1]), math.sin(0.5 * angles[1])
    row = np.array([0.0, 0.0, optics.BASE_HEIGHT, cp * cr, cp * sr, sp * cr, -sp * sr])
    if lens == "crop":
        x, y = rng.uniform(3.95, 4.55), rng.uniform(-0.40, 0.40)
    else:
        x, y = rng.uniform(1.18, 1.34), rng.uniform(-0.12, 0.12)
    target = camera.Post(
        x,
        y,
        rng.uniform(0.5, 1.5),
        rng.uniform(-math.pi, math.pi),
        int(rng.integers(50)),
    )
    factor = 2.0 if stress else 1.0
    exposure = optics.Exposure(
        brightness=rng.uniform(0.34, 1.1),
        sigma_px=rng.uniform(0.065, 0.155) * factor,
        missing=rng.uniform(0.012, 0.14) * factor,
        bias_px=rng.normal() * 0.035 * factor,
        blur_px=rng.uniform(0.28, 0.56) * factor,
    )
    measured = 9.807 * optics.chassis(row)[2] + rng.normal(size=3) * (0.020 * factor)
    up = horizon.Up(clock.Stamp(1, 240, 1), tuple(map(float, measured)))
    return row, target, exposure, up


def pair(seed, i, device, case):
    """The repeated-ID and second-ID images contain two physical posts."""
    from dataclasses import replace

    if case not in CASES:
        raise ValueError("unknown camera case")
    row, target, exposure, up = snapshot(seed, i, device.name, stress=case == "tilt")
    posts = (target,)
    if case == "wrong":
        posts = (replace(target, marker_id=(target.marker_id + 1) % 50),)
    if case in ("repeat", "other"):
        change = 0 if case == "repeat" else 11
        extra = replace(
            target,
            north=float(target.north - math.copysign(0.49, target.north)),
            marker_id=(target.marker_id + change) % 50,
        )
        posts = (target, extra)
    if case in ("large", "small"):
        posts = (replace(target, face_m=0.21 if case == "large" else 0.19),)
    raw = optics.capture(
        device,
        row,
        posts,
        up.stamp,
        1,
        np.random.default_rng([seed, 1487, i]),
        exposure,
    )
    if case in ("long", "short", "drift"):
        raw.depth[:] *= {"long": 1.035, "short": 0.965, "drift": 1.01}[case]
    if case == "stripe":
        raw.depth[:, ::3] *= 1.16
    aligned = device.horizon.level(raw, device.serial, up, now=266, epoch=1)
    return (target, aligned)


def measure(view, method):
    target, aligned = view
    frame = aligned.image
    try:
        result = METHODS[method](
            frame.gray, frame.depth, frame.camera, target.marker_id, 0.15, 0.20
        )
    except post_observation.Rejected as exc:
        return {"reject": str(exc)}
    x, y, z = result.optical_m
    xy = aligned.optical_origin.point(z, -x)
    return dict(
        error_m=math.dist(xy, (target.east, target.north)),
        faces=result.faces,
        height_error_m=abs(aligned.height_m - y - target.height_m),
    )


def summarize(rows):
    accepted = [x for x in rows if "error_m" in x]

    def error(key):
        a = [x[key] for x in accepted]
        if not a:
            return None
        return dict(
            zip(("median", "p95", "max"), np.quantile(a, [0.5, 0.95, 1.0]).tolist())
        )

    return dict(
        n=len(rows),
        accepted=len(accepted),
        within_50_mm=sum(x["error_m"] <= 0.05 for x in accepted),
        two_faces=sum(x["faces"] == 2 for x in accepted),
        xy_m=error("error_m"),
        altitude_m=error("height_error_m"),
        rejected=dict(Counter(x["reject"] for x in rows if "reject" in x)),
    )


def describe(cases):
    report = {}
    for case in CASES:
        items = [x[case] for x in cases]
        data = {k: summarize([v[k] for v in items]) for k in METHODS}

        # Success requires <= 5 cm for positives, refusal for negatives.
        def success(row):
            return [
                int(
                    ("reject" in row[k])
                    if case in NEGATIVES
                    else row[k].get("error_m", math.inf) <= 0.05
                )
                for k in METHODS
            ]

        delta = np.diff(np.array([success(row) for row in items]), axis=1).ravel()
        rng = np.random.default_rng(2731)
        diffs = np.empty(4000)
        for j in range(0, 4000, 100):
            diffs[j : j + 100] = np.mean(
                delta[rng.integers(len(delta), size=(100, len(delta)))], axis=1
            )
        data["paired"] = dict(
            mean=float(delta.mean()),
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            interval95=np.quantile(diffs, [0.025, 0.975]).tolist(),
        )
        report[case] = data
    return report


def sources():
    files = [
        Path(m.__file__)
        for m in (
            optics,
            camera,
            clock,
            horizon,
            mount,
            virtual_survey,
            post_prism,
            post_fit,
            post_observation,
        )
    ]
    return {x.name: digest(x.read_bytes()) for x in files + [Path(__file__)]}


def run(out, seed, n, names, *, verify=False):
    from time import perf_counter

    start = perf_counter()
    cv.setNumThreads(1)

    def publish(path, value):
        if verify:
            if path.read_bytes() != value:
                raise ValueError("camera trial mismatch")
        else:
            seal(path, value)

    for name in names:
        lens = optics.lens(name)
        folder = out / name
        meta = canonical(
            dict(
                format="stationary-prism-1",
                scope="synthetic",
                seed=natural(seed, 0, 2**32 - 1),
                n=natural(n, 1, 4096),
                mode=name,
                versions=dict(
                    opencv=cv.__version__,
                    numpy=np.__version__,
                    mujoco=mj.mj_versionString(),
                ),
                survey=digest(lens.survey),
                code=sources(),
                cases=CASES,
            )
        )
        publish(folder / "spec.json", meta)
        rows = []
        for i in range(n):
            group = {}
            for case in CASES:
                view = pair(seed, i, lens, case)
                group[case] = {method: measure(view, method) for method in METHODS}
            rows.append(group)
            if (i + 1) % 32 == 0:
                print(
                    name, i + 1, "of", n, round(perf_counter() - start, 2), flush=True
                )
        data = b"".join(
            canonical(dict(index=i, results=row)) + b"\n" for i, row in enumerate(rows)
        )
        publish(folder / "observations.jsonl", data)
        report = (
            canonical(
                dict(spec=digest(meta), records=digest(data), trials=describe(rows))
            )
            + b"\n"
        )
        publish(folder / "results.json", report)
        print(name, digest(report), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("sensors", choices=SENSORS, nargs="+")
    p.add_argument("--count", type=int, default=1024)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(args.out, args.seed, args.count, args.sensors, verify=args.verify)


if __name__ == "__main__":
    main()
