"""Check paired auxiliary and RGB-D files locally without changing calibration."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile

import cv2 as cv
import numpy as np
from grasp_revisit import recording as R
from grip_depth import pair_review as pair
from rover_replay.records import canonical, digest, identifier, natural, parse

from . import measure as M, plane

FORMAT = "table-marker-pair-v1"
MAX_AGE_MS = 10_000


def marker_info(spec, images, capture_key, when):
    return dict(
        schema=FORMAT,
        source=spec["source"],
        run_id=spec["run_id"],
        epoch=spec["epoch"],
        capture_sha256=capture_key,
        layout_sha256=M.LAYOUT,
        plate_id="synthetic-plate",
        witness_id="synthetic-base",
        frames=[
            dict(
                sensor_id=c["sensor_id"],
                calibration_id=c["calibration_id"],
                image_ms=when,
                error_ms=1,
                settled=True,
                sha256=digest(im.tobytes()),
            )
            for c, im in zip(spec["cameras"], images, strict=True)
        ],
    )


def write_fixture(folder, seed, key, verify=False):
    from grasp_revisit.trial import Scene
    from . import fixture as F

    spec, data = Scene(seed, "low", "holes").images()
    actual = spec["cameras"]
    images = F.pair(seed, key, actual)
    spec = F.replace_spec(spec, F.reported(actual, seed, key))
    # Capture the markers first. Tool and depth data follow on the same clock.
    spec["first_ms"] += 5000
    spec["now_ms"] += 5000
    for rows in spec["frames"]:
        for v in rows:
            v["image_ms"] += 5000
            v["depth_ms"] += 5000
    R.save(folder / "frames.npz", data, verify)
    capture_key = R.save(folder / "capture.json", canonical(spec) + b"\n", verify)
    info = marker_info(spec, images, capture_key, 100)
    for i, im in enumerate(images):
        R.save(folder / f"eye{i}.gray", im.tobytes(), verify)
    return R.save(folder / "markers.json", canonical(info) + b"\n", verify)


def load_metadata(path):
    if path.stat().st_size > 100_000:
        raise ValueError("oversized capture metadata")
    raw = path.read_bytes()
    return parse(raw), digest(raw)


def linked(spec, capture_key, markers):
    """Bind auxiliary exposures to a validated RGB-D capture on a common clock."""
    pair.fields(
        markers,
        "schema source run_id epoch capture_sha256 layout_sha256 plate_id witness_id frames",
    )
    if (
        markers["schema"] != FORMAT
        or markers["source"] != spec["source"]
        or markers["run_id"] != spec["run_id"]
        or natural(markers["epoch"], 1) != spec["epoch"]
        or markers["capture_sha256"] != capture_key
        or markers["layout_sha256"] != M.LAYOUT
        or identifier(markers["plate_id"]) == identifier(markers["witness_id"])
        or type(markers["frames"]) is not list
        or len(markers["frames"]) != 2
    ):
        raise ValueError("auxiliary recording mismatch")
    earliest = min(
        min(record["image_ms"], record["depth_ms"]) - record["error_ms"]
        for rows in spec["frames"]
        for record in rows
    )
    stamps = []
    for c, m in zip(spec["cameras"], markers["frames"], strict=True):
        pair.fields(m, "sensor_id calibration_id image_ms error_ms settled sha256")
        time = natural(m["image_ms"])
        e = natural(m["error_ms"], 0, 2)
        if (
            m["sensor_id"] != c["sensor_id"]
            or m["calibration_id"] != c["calibration_id"]
            or m["settled"] is not True
            or time < e
            or time + e >= earliest
            or spec["now_ms"] - (time - e) > MAX_AGE_MS
        ):
            raise ValueError("stale, unordered or unbound marker image")
        stamps.append((time, e))
    (a, s), (b, t) = stamps
    if abs(a - b) + s + t > 10:
        raise ValueError("auxiliary pair timing")


def read_image(path, expected):
    if path.stat().st_size != M.SIZE**2:
        raise ValueError("marker image size")
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError("marker image changed")
    return np.frombuffer(data, dtype=np.uint8).reshape(M.SIZE, M.SIZE)


def review(folder):
    spec, capture = load_metadata(folder / "capture.json")
    markers, auxiliary = load_metadata(folder / "markers.json")
    rgb, depth = pair.read_arrays(folder / "frames.npz", spec["sha256"], extended=True)
    R.prepare(spec, rgb, depth)
    linked(spec, capture, markers)
    images = [
        read_image(folder / f"eye{i}.gray", row["sha256"])
        for i, row in enumerate(markers["frames"])
    ]
    views, evidence = M.inspect(spec["cameras"], images)
    checks = plane.check(spec["cameras"], depth[:, :5])
    verdict = evidence.decision if plane.passed(checks) else "hold"
    return dict(
        format="observed-table-check-v1",
        scope="offline-diagnostic",
        approval=False,
        source=spec["source"],
        run_id=spec["run_id"],
        epoch=spec["epoch"],
        capture_sha256=capture,
        markers_sha256=auxiliary,
        layout_sha256=M.LAYOUT,
        plate_id=markers["plate_id"],
        witness_id=markers["witness_id"],
        decision=verdict,
        planar=asdict(evidence),
        depth_planes=[asdict(v) for v in checks],
        cameras=[asdict(v) for v in views],
        time_since_markers_ms=max(
            spec["now_ms"] - v["image_ms"] for v in markers["frames"]
        ),
        components={
            m.__name__: digest(Path(m.__file__).read_bytes()) for m in (M, plane)
        },
    )


def main():
    from .fixture import CONDITIONS

    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task", required=True)
    demo = sub.add_parser("fixture")
    demo.add_argument("--case", choices=CONDITIONS, default="common")
    demo.add_argument("--seed", type=int, default=1287102000)
    inspect = sub.add_parser("review")
    for cmd in (demo, inspect):
        cmd.add_argument("folder", type=Path)
        cmd.add_argument("--verify", action="store_true")
    inspect.add_argument("output", type=Path)
    a = p.parse_args()
    cv.setNumThreads(1)
    try:
        if a.task == "fixture":
            print(
                write_fixture(a.folder, natural(a.seed, 1, 2**31 - 1), a.case, a.verify)
            )
        else:
            doc = review(a.folder)
            print(doc["decision"], R.save(a.output, canonical(doc) + b"\n", a.verify))
    except (
        KeyError,
        ValueError,
        TypeError,
        IndexError,
        cv.error,
        OSError,
        OverflowError,
        RecursionError,
        BadZipFile,
    ) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
