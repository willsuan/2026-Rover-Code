"""Can an unchanged stereo map support several missing right exposures?"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, seal
from stereo_odometry import motion
from stereo_odometry.window.source import RESERVED, resolve
from study_io.opencv import serial

from . import collect, filter, geometry as g, rays, render

STEPS = 5
STRIDE = 64


@dataclass(frozen=True)
class State:
    left: np.ndarray
    depth: g.Depth
    current_from_anchor: np.ndarray


@dataclass(frozen=True)
class Exposure:
    state: State | None
    image: np.ndarray
    coverage: float
    status: str


def forecast(anchor, origin, previous, left, model, elapsed_us):
    """Inputs during the outage contain only observed left frames and old geometry."""

    def refuse(reason):
        return Exposure(None, anchor.right.astype(np.float32), 0.0, reason)

    if not 0 < elapsed_us <= collect.GAP_US:
        return refuse("expired")
    if previous is None:
        return refuse("broken_chain")
    cam = anchor.camera
    try:
        step = g.locate(cam, previous.left, left, previous.depth)
    except motion.Lost as exc:
        return refuse(str(exc))
    pose = step.current_from_previous @ previous.current_from_anchor
    depth = g.project(cam, origin.depth, pose)
    right = g.project(cam, origin.depth, g.right_from_left(cam) @ pose)
    sites = rays.describe(anchor, left, right, pose)
    values = model.predict(sites.data)
    image = render.image_like(anchor.right, sites.indices, values.intensity)
    return Exposure(
        State(left, depth, pose), image, len(sites.indices) / image.size, "ok"
    )


def trials(stream, first, last, model):
    origin = anchor = prefix = None
    start = 0
    for index, stamp, images in stream:
        age = (index - first) % STRIDE
        if age == 0:
            if index + STEPS > last:
                break
            anchor = images
            origin = prefix = State(images.left, g.measure(images), np.eye(4))
            start = stamp
        elif age <= STEPS:
            elapsed = stamp - start
            direct = forecast(anchor, origin, origin, images.left, model, elapsed)
            chained = (
                direct
                if age == 1
                else forecast(anchor, origin, prefix, images.left, model, elapsed)
            )
            prefix = chained.state

            # Only this score pass reads the hidden image. No right or synthesized
            # image enters the prefix or the next prediction.
            def error(image):
                return float(
                    np.abs(image.astype(np.float32) - images.right).mean(dtype=float)
                )

            result = dict(
                index=index,
                age=age,
                elapsed_us=elapsed,
                carry=error(anchor.right),
                left=error(images.left),
            )
            for name, output in (("direct", direct), ("chained", chained)):
                result[name] = error(output.image)
                result[name + "_coverage"] = output.coverage
                result[name + "_status"] = output.status
            yield result


def summarize(rows):
    result = []
    for age in range(1, STEPS + 1):
        subset = [row for row in rows if row["age"] == age]
        if not subset:
            raise ValueError("missing outage age")
        stats = dict(age=age, trials=len(subset))
        for key in (
            "elapsed_us",
            "carry",
            "left",
            "direct",
            "chained",
            "direct_coverage",
            "chained_coverage",
        ):
            stats[key] = float(np.mean([row[key] for row in subset]))
        for key in ("direct_status", "chained_status"):
            stats[key] = dict(Counter(row[key] for row in subset))
        result.append(stats)
    return result


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("section", type=int, choices=RESERVED)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    checks = serial()
    cv.setRNGSeed(collect.SEED)
    route = resolve(a.section)
    models, identity = filter.load(a.model)
    rows = list(
        trials(route.frames(a.root), route.first, route.last, models["temporal"])
    )
    if len(rows) != len(range(route.first, route.last - STEPS + 1, STRIDE)) * STEPS:
        raise ValueError("incomplete outage replay")
    summary = summarize(rows)
    seal(
        a.output,
        canonical(
            dict(
                model=identity,
                archive=route.archive,
                section=a.section,
                checks=checks,
                rows=rows,
                summary=summary,
            )
        ),
    )
    print(summary)


if __name__ == "__main__":
    main()
