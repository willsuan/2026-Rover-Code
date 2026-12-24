"""Extract a small, inspectable set of command tapes and genuine virtual camera frames."""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import numpy as np

from clearance_study import inspection
from post_approach import archive, mission, optics, capture as sensor
from rover_dynamics.run import Motor
from rover_replay.camera import _tile
from rover_replay.records import canonical, digest, seal
from stop_replay.recorder import Recorder

# These cases are selected for inspection. Do not score them as a test set.
SELECTION = (
    ("combined", 88, ("region", "map_region")),
    ("combined", 43, ("region", "map_region")),
    ("test", 134, ("region", "fixed")),
)


def marker(post):
    # Keep the same clockwise winding, quiet zone and cells as the rasterizer.
    raw = _tile(post.marker_id)
    cells = raw[12::24, 12::24]
    if cells.shape != (8, 8) or not np.array_equal(
        raw, cells.repeat(24, 0).repeat(24, 1)
    ):
        raise ValueError("unexpected post raster")
    return dict(**asdict(post), cells=(cells // 255).ravel().tolist())


def preview(image):
    ok, raw = cv.imencode(".png", image.gray, [cv.IMWRITE_PNG_COMPRESSION, 9])
    if not ok or not np.array_equal(cv.imdecode(raw, cv.IMREAD_GRAYSCALE), image.gray):
        raise ValueError("camera image changed")
    return dict(ms=image.stamp.ms - 2000, png=base64.b64encode(raw).decode("ascii"))


def run_lengths(u):
    boundaries = [*list(np.flatnonzero((u[1:] != u[:-1]).any(1)) + 1), len(u)]
    return [[int(i), *u[i - 1].tolist()] for i in boundaries]


def branch(row, arrays, c, scene, part, name):
    raw = {k: v[mission.ARMS.index(name)] for k, v in arrays.items()}
    archived = row["arms"][name]
    outcome = inspection.compare(row, arrays, name, archive.SEED, part)["support"]
    rec = sensor.record(mission.trace_view(raw), scene, optics.lens("wide"))
    if list(rec.receipts) != archived["shots"]["wide"]:
        raise ValueError("terminal exposure identity")
    rig = Recorder(c.ground, Motor(**c.motor))
    log = rig.simulate(raw["commands"])
    for k in (
        "qpos",
        "pose",
        "commands",
        "twist",
        "rates",
        "tilt",
        "belly",
        "normal",
        "peak",
    ):
        observed = log.contact.peak if k == "peak" else getattr(log.trace, k)
        if not np.array_equal(raw[k], observed):
            raise ValueError("recording mismatch " + k)
    # The reference overlay is a display polyline, never control input.
    return dict(
        actions=run_lengths(raw["commands"]),
        route_mm=np.rint(raw["intended"][::5, :2] * 1000).astype(int).tolist(),
        key=log.key,
        gap=archived["gap"],
        views=[preview(p.image) for p in rec.packets],
        receipts=rec.receipts,
        held=archived["summary"]["first_hold"],
        verdict=outcome,
    )


def inspect(root, part, index, arms):
    source = archive.stored(root, part)
    if source.recipe["seed"] != archive.SEED or source.recipe["arms"] != list(
        mission.ARMS
    ):
        raise ValueError("expected the held-out post archive")
    row, arrays = next(source.read(index=index))
    c, scene = mission.conditions(archive.SEED, part, index)
    return dict(
        seed=archive.SEED,
        part=part,
        index=index,
        ground=asdict(c.ground),
        motor=c.motor,
        post=marker(scene.post),
        branches={k: branch(row, arrays, c, scene, part, k) for k in arms},
    )


def main():
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    rows = [inspect(args.archive, *item) for item in SELECTION]
    data = canonical(dict(format="post-replays-1", courses=rows)) + b"\n"
    if args.verify:
        if args.path.read_bytes() != data:
            raise ValueError("different camera or approach records")
    else:
        seal(args.path, data)
    print(len(data), digest(data))


if __name__ == "__main__":
    main()
