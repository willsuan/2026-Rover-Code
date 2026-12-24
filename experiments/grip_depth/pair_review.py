"""Read two short, calibrated stereo recordings for offline review only.

The inspector has no ROS node, arm model, motion callback or actuator output.
An observed point is a pixel hypothesis under synthetic assumptions.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from rover_replay.clock import Stamp
from rover_replay.records import (
    canonical,
    digest,
    finite,
    identifier,
    natural,
    parse,
    seal,
)
from .active import decide
from .burst import Exposure
from .head_data import LOOKS, observe
from .head_observer import HeadObserver
from .scene import Rig, View
from .surface import Surface

FORMAT = "paired-rectified-v1"
EXTENDED = "paired-rectified-nine-v1"
AXES = "table_to_optical_m"
INPUT = "rgb8_axial_float32_m"
FILES = {"rgb.npy", "depth.npy"}


def fields(value, names):
    if type(value) is not dict or set(value) != set(names.split()):
        raise ValueError("unexpected fields")


def read_arrays(path, expected, *, extended=False):
    count = 9 if extended else 5
    if path.stat().st_size > 500_000 * count:
        raise ValueError("recording size")
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError("capture digest")
    with ZipFile(io.BytesIO(data)) as archive:
        if (
            len(archive.infolist()) != 2
            or set(archive.namelist()) != FILES
            or any(m.file_size > 205_000 * count for m in archive.infolist())
        ):
            raise ValueError("capture members")
    with np.load(io.BytesIO(data), allow_pickle=False) as packed:
        rgb, depth = packed["rgb"], packed["depth"]
        if (
            rgb.shape != (2, count, 160, 160, 3)
            or rgb.dtype != np.uint8
            or depth.shape != (2, count, 160, 160)
            or depth.dtype != np.float32
            or np.any(np.isinf(depth))
            or np.any(depth <= 0)
        ):
            raise ValueError("capture arrays")
        return rgb, depth


def geometry(camera):
    fields(
        camera, "sensor_id calibration_id focal_px principal_px rotation translation_m"
    )
    name = identifier(camera["sensor_id"])
    key = identifier(camera["calibration_id"])
    f = camera["focal_px"]
    if not finite(f) or not 100 <= f <= 300 or camera["principal_px"] != [79.5, 79.5]:
        raise ValueError("intrinsics")
    rotation = np.asarray(camera["rotation"])
    t = np.asarray(camera["translation_m"])
    if (
        any(
            x.dtype.kind not in "iuf" or not np.isfinite(x).all() for x in (rotation, t)
        )
        or rotation.shape != (3, 3)
        or t.shape != (3,)
    ):
        raise ValueError("extrinsics")
    return (
        name,
        key,
        float(f),
        Rig(rotation.astype(float), float(t[2]), tuple(map(float, t[:2]))),
    )


def prepare(record, rgb, depth, *, extended=False):
    count = 9 if extended else 5
    if rgb.shape != (2, count, 160, 160, 3) or depth.shape != (2, count, 160, 160):
        raise ValueError("wrong burst size")
    fields(
        record,
        "schema source run_id epoch now_ms channels transform cameras frames sha256",
    )
    if (
        record["schema"] != (EXTENDED if extended else FORMAT)
        or record["source"] not in ("synthetic", "recorded")
        or record["channels"] != INPUT
        or record["transform"] != AXES
    ):
        raise ValueError("recording contract")
    identifier(record["run_id"])
    epoch = natural(record["epoch"], 1)
    now = natural(record["now_ms"])
    if not all(
        type(record[k]) is list and len(record[k]) == 2 for k in ("cameras", "frames")
    ):
        raise ValueError("view count")
    # Independent views and frames are required by the temporal support count.
    # Identical raw payloads copied under new stamps cannot add support.
    observed = set()
    for i in range(2):
        for j in range(count):
            fingerprint = digest(rgb[i, j].tobytes() + depth[i, j].tobytes())
            if fingerprint in observed:
                raise ValueError("repeated frame")
            observed.add(fingerprint)
    cameras = [geometry(m) for m in record["cameras"]]
    if any(len({c[k] for c in cameras}) != 2 for k in (0, 1)):
        raise ValueError("repeated source")
    eyes = [-r.rotation.T @ r.translation for *_, r in cameras]
    if np.linalg.norm(eyes[0] - eyes[1]) < 0.035:
        raise ValueError("insufficient separation")
    pair = []
    times = []
    for index, (sensor, key, f, rig) in enumerate(cameras):
        rows = record["frames"][index]
        if type(rows) is not list or len(rows) != count:
            raise ValueError("frame count")
        exposures = []
        stamps = []
        for j, row in enumerate(rows):
            fields(
                row,
                "sensor_id calibration_id epoch seq image_ms depth_ms error_ms settled",
            )
            if (
                row["sensor_id"] != sensor
                or row["calibration_id"] != key
                or natural(row["epoch"], 1) != epoch
            ):
                raise ValueError("capture binding")
            a, b = natural(row["image_ms"]), natural(row["depth_ms"])
            uncertainty = natural(row["error_ms"], 0, 2)
            if abs(a - b) + 2 * uncertainty > 10 or max(a, b) > now:
                raise ValueError("capture timing")
            stamp = Stamp(epoch, min(a, b), uncertainty)
            image = View(rgb[index, j], depth[index, j], f)
            exposures.append(
                Exposure(stamp, natural(row["seq"], 1), key, row["settled"], image)
            )
            stamps.append((a, b, uncertainty))
        pair.append(
            observe(tuple(exposures), now, epoch, rig, key, index, registered=True)
        )
        times.append(stamps)
    if any(
        max(abs(a - c), abs(b - d)) + s + t > 10
        for (a, b, s), (c, d, t) in zip(*times, strict=True)
    ):
        raise ValueError("cross-view timing")
    return pair


def evaluate(folder, head_dir, surface_dir, *, swept=False):
    raw = (folder / "capture.json").read_bytes()
    record = parse(raw)
    rgb, depth = read_arrays(folder / "frames.npz", record["sha256"])
    pair = prepare(record, rgb, depth)
    observer = HeadObserver(head_dir)
    surface = Surface(surface_dir)
    choice = decide(pair, observer, surface, swept=swept)
    result = dict(
        schema="paired-review-v1",
        scope="offline-synthetic-model",
        source=record["source"],
        run_id=record["run_id"],
        approval=False,
        decision_ms=record["now_ms"],
        capture_sha256=digest(raw),
        head_sha256=digest((head_dir / "head.json").read_bytes()),
        surface_sha256=digest((surface_dir / "surface.json").read_bytes()),
        outcome=choice.reason,
        identity_score=choice.identity,
        identity_cutoff=observer.cutoff,
        surface_cutoff=surface.cutoff,
        angular_difference_rad=choice.axis_error,
        cross_axis_disagreement_m=choice.cross_error,
        view_status=[v.candidate.quality for v in pair],
        proposal=None,
    )
    if choice.pick:
        chosen = choice.pick.chosen
        index = chosen.index
        x, y = chosen.pixel
        result["proposal"] = dict(
            sensor_id=record["cameras"][index]["sensor_id"],
            pixel=[x, y],
            fused_axial_depth_m=float(pair[index].image.depth[y, x]),
            lower_surface_score=choice.pick.score,
        )
    if swept:
        result["screen"] = "observed-finger-corridors-v1"
    return result, pair, choice


def inspect(folder, head_dir, surface_dir, *, swept=False):
    return evaluate(folder, head_dir, surface_dir, swept=swept)[0]


def encoded_fixture(seed, style, label, cover, *, barriers=None, extended=False):
    from .scene import sequence, calibration

    cams = []
    rows = []
    rgb, depth = [], []
    for i, look in enumerate(LOOKS):
        rig = calibration(seed, style, look=look)
        frames, _ = sequence(
            seed,
            label,
            style,
            look=look,
            sample=1 + i * 8,
            count=5,
            cover=cover,
            barriers=barriers,
        )
        if extended:
            more, _ = sequence(
                seed,
                label,
                style,
                look=look,
                sample=17 + 4 * i,
                count=4,
                cover=cover,
                barriers=barriers,
            )
            frames = frames + more
        name = f"fixture-{i}"
        key = f"static-{i}"
        cams.append(
            dict(
                sensor_id=name,
                calibration_id=key,
                focal_px=frames[0].focal,
                principal_px=[79.5, 79.5],
                rotation=rig.rotation.tolist(),
                translation_m=rig.translation.tolist(),
            )
        )
        rows.append(
            [
                dict(
                    sensor_id=name,
                    calibration_id=key,
                    epoch=1,
                    seq=j + 1,
                    image_ms=20 * j,
                    depth_ms=20 * j,
                    error_ms=1,
                    settled=True,
                )
                for j in range(len(frames))
            ]
        )
        rgb.append([f.rgb for f in frames])
        depth.append([f.depth for f in frames])
    buf = io.BytesIO()
    np.savez(buf, rgb=np.array(rgb), depth=np.array(depth))
    raw = buf.getvalue()
    info = dict(
        schema=EXTENDED if extended else FORMAT,
        source="synthetic",
        run_id=f"inspection-{seed}",
        epoch=1,
        now_ms=170 if extended else 90,
        channels=INPUT,
        transform=AXES,
        cameras=cams,
        frames=rows,
        sha256=digest(raw),
    )
    return info, raw


def fixture(folder, seed, style, label, cover, *, barriers=None):
    info, raw = encoded_fixture(seed, style, label, cover, barriers=barriers)
    seal(folder / "frames.npz", raw)
    seal(folder / "capture.json", canonical(info) + b"\n")
    return info


def main():
    from .scene import DISTORTIONS
    from .head_data import TRAIN_TOOLS, HELD_TOOLS

    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("fixture")
    demo.add_argument("folder", type=Path)
    demo.add_argument("--seed", type=int, default=910484)
    demo.add_argument("--style", choices=DISTORTIONS, default="gravel")
    demo.add_argument(
        "--label", choices=("pick", *TRAIN_TOOLS, *HELD_TOOLS), default="pick"
    )
    demo.add_argument("--cover", action="store_true")
    read = sub.add_parser("inspect")
    for name in ("folder", "head", "surface"):
        read.add_argument(name, type=Path)
    read.add_argument("--output", type=Path)
    read.add_argument(
        "--swept",
        action="store_true",
        help="require visual clearance along both pad corridors",
    )
    args = p.parse_args()
    cv.setNumThreads(1)
    if args.command == "fixture":
        info = fixture(args.folder, args.seed, args.style, args.label, args.cover)
        print(info["sha256"])
    else:
        result = inspect(args.folder, args.head, args.surface, swept=args.swept)
        if args.output:
            seal(args.output, canonical(result) + b"\n")
        print(canonical(result).decode())


if __name__ == "__main__":
    main()
