"""Independent repeat of the prism experiment with extra image-space vetoes."""

from __future__ import annotations
from dataclasses import replace
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from time import perf_counter
import argparse
import math

import cv2 as cv
import numpy as np
import mujoco as mj

from perception import post_fit, post_check, post_observation
from stereo_odometry import devon
from rover_replay.records import digest, canonical, seal, natural

from . import optics, camera_trial as base

SEED = 753499
MODES = ("scene", "second", "different", "incomplete")
TESTS = base.CASES + MODES
REFUSE = base.NEGATIVES + MODES[1:]
ALGS = ("rigid", "checked")


def render(seed, i, device, name, background):
    """Measured background luminance is for visual clutter only.

    Draw the synthetic post in raw coordinates before camera leveling.
    No range samples are fabricated on the recorded landscape.
    """
    row, p, exposure, up = base.snapshot(seed, i, device.name)
    rng = np.random.default_rng([seed, 1823, i])
    posts = (p,)
    if name != "scene":
        if name not in MODES:
            raise ValueError("background trial")
        offset = rng.uniform(0.34, 0.65)
        q = replace(
            p,
            north=float(p.north - math.copysign(offset, p.north)),
            east=float(p.east + rng.uniform(-0.06, 0.15)),
            yaw=rng.uniform(-math.pi, math.pi),
            marker_id=(p.marker_id + (7 if name == "different" else 0)) % 50,
        )
        posts = (p, q)
    frame = optics.capture(
        device,
        row,
        posts,
        up.stamp,
        1,
        np.random.default_rng([seed, 1487, i]),
        exposure,
    )
    _, depth, _ = optics.raster(device, row, posts)
    k = device.camera
    intensity = cv.resize(
        background, (k.width, k.height), interpolation=cv.INTER_LINEAR
    )
    # Subtract only the contribution of the original constant backdrop.
    # Use the same integration kernel as the virtual camera.
    visible = np.isfinite(depth).astype("f4")
    if name == "incomplete":
        _, first, _ = optics.raster(device, row, (p,))
        candidate = (~np.isfinite(first)) & np.isfinite(depth)
        if candidate.any():
            u = np.flatnonzero(candidate.any(0))
            removed = candidate & (np.arange(k.width) < u[0] + 0.42 * (u[-1] - u[0]))
            visible[removed] = 0.0
            frame.depth[removed] = np.nan
            frame.gray[removed] = 161
    opacity = cv.GaussianBlur(visible, (5, 5), exposure.blur_px)
    brightness = frame.gray + (1.0 - opacity) * (intensity.astype("f4") - 161.0)
    raw = replace(frame, gray=np.rint(brightness).clip(0.0, 255.0).astype("u1"))
    return p, device.horizon.level(raw, device.serial, up, now=266, epoch=1)


def result(target, view, method):
    frame = view.image
    try:
        x = method(frame.gray, frame.depth, frame.camera, target.marker_id)
    except post_observation.Rejected as exc:
        return {"reject": str(exc)}, None
    u, v, z = x.optical_m
    loc = view.optical_origin.point(z, -u)
    return dict(
        error_m=math.dist(loc, (target.east, target.north)),
        faces=x.faces,
        height_error_m=abs(view.height_m - v - target.height_m),
    ), x


def outcomes(pair):
    target, view = pair
    rigid, estimate = result(target, view, post_fit.observe)
    checked = rigid
    if estimate is not None:
        try:
            post_check.screen(estimate, view.image.gray, view.image.camera, 0.15, 0.2)
        except post_observation.Rejected as exc:
            checked = {"reject": str(exc)}
    return dict(rigid=rigid, checked=checked)


def report(rows):
    table = {}
    for key in TESTS:
        item = {a: base.summarize([r[key][a] for r in rows]) for a in ALGS}
        changed = Counter()
        for r in rows:
            x = r[key]
            if "reject" not in x["rigid"] and "reject" in x["checked"]:
                changed[x["checked"]["reject"]] += 1
        item["extra_holds"] = dict(changed)
        table[key] = item
    return table


def scenes(source, n, section):
    first, last = devon.SEQUENCES[section]
    if n > last - first + 1:
        raise ValueError("too few distinct scenes")
    seq = np.rint(np.linspace(first, last, n)).astype(int)
    path = devon.checked(source, devon.name(section))
    with ZipFile(path) as z:
        for index in seq:
            yield (
                int(index),
                devon.decode(z.read(f"grey-rectified-left-{index:06}.pgm")),
            )


def run(source, out, lens, n, seed, section, verify=False):
    cv.setNumThreads(1)

    def publish(path, value):
        if verify:
            if path.read_bytes() != value:
                raise ValueError("changed screening output")
        else:
            seal(path, value)

    files = [Path(__file__), Path(post_check.__file__), Path(devon.__file__)]
    device = optics.lens(lens)
    root = out / lens
    spec = dict(
        format="stationary-prism-screen-1",
        scope="synthetic-with-recorded-background",
        n=natural(n, 1, 1500),
        section=section,
        source=devon.HASHES[devon.name(section)],
        seed=natural(seed, 0, 2**32 - 1),
        tests=TESTS,
        mode=lens,
        survey=digest(device.survey),
        code={**base.sources(), **{p.name: digest(p.read_bytes()) for p in files}},
        versions=dict(
            opencv=cv.__version__, mujoco=mj.mj_versionString(), numpy=np.__version__
        ),
    )
    meta = canonical(spec)
    publish(root / "spec.json", meta)
    rows = []
    start = perf_counter()
    for i, (frame, bg) in enumerate(scenes(source, n, section)):
        d = {case: outcomes(base.pair(seed, i, device, case)) for case in base.CASES}
        d.update({key: outcomes(render(seed, i, device, key, bg)) for key in MODES})
        rows.append(dict(index=i, frame=frame, **d))
        if (i + 1) % 32 == 0:
            print(lens, i + 1, "of", n, round(perf_counter() - start, 2), flush=True)
    packed = b"".join(canonical(row) + b"\n" for row in rows)
    publish(root / "observations.jsonl", packed)
    data = (
        canonical(dict(spec=digest(meta), records=digest(packed), trials=report(rows)))
        + b"\n"
    )
    publish(root / "results.json", data)
    print(lens, digest(data), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("lenses", choices=base.SENSORS, nargs="+")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--count", type=int, default=1024)
    p.add_argument("--section", type=int, choices=devon.SEQUENCES, default=8)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    for lens in args.lenses:
        run(
            args.source,
            args.out,
            lens,
            args.count,
            args.seed,
            args.section,
            args.verify,
        )


if __name__ == "__main__":
    main()
