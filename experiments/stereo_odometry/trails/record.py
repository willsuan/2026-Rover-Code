"""Record each causal camera-only transition. No GPS or attitude readers here."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from study_io import opencv
from .. import devon
from ..window import capture, fast, native, source, stream
from . import scale


DEVELOPMENT = source.DEVELOPMENT
RETROSPECTIVE = source.RESERVED
NEW = {
    4: (
        10208,
        12265,
        "bad27fc19c0b9089b58098914198f44f661bc48e67d2ff617bac530ec0ce1299",
    ),
    18: (
        43419,
        45112,
        "575bdb4b6e48ed8b2b8eddc81dc7e44b1410fcfdeb631062f8ed58411a3613a2",
    ),
}
ALL = (*DEVELOPMENT, *RETROSPECTIVE, *NEW)
METHODS = ("reference", "reduced")


def route(number):
    if type(number) is not int or number not in ALL:
        raise ValueError("unknown route")
    if number in NEW:
        return source.Route(number, *NEW[number])
    return source.resolve(number)


def identity(r):
    base = Path(__file__).resolve().parent
    codes = {}
    for part, files in [
        (base, "record.py scale.py patch.cpp"),
        (
            base.parent,
            "devon.py descriptors.py sparse.py pipeline.py motion.py refine.py",
        ),
        (
            base.parent / "window",
            "fast.py capture.py landmarks.py stream.py native.py bundle.py tracker.py source.py",
        ),
        (base.parents[2] / "tools/stereo_window", "binding.cpp elimination.hpp"),
    ]:
        for file in files.split():
            path = part / file
            codes[path.relative_to(base.parents[2]).as_posix()] = digest(
                path.read_bytes()
            )
    return dict(
        format="stereo-trails-1",
        route=asdict(r),
        camera=asdict(devon.CAMERA),
        reduced=asdict(scale.Scale()),
        source=devon.HASHES["rover-traverse-logs.zip"],
        numpy=np.__version__,
        opencv=cv.__version__,
        seed=86,
        code=codes,
    )


def reader(cam, method):
    if method not in METHODS:
        raise ValueError("unknown method")
    if method == "reference":
        return stream.Reader(cam, solver=native.solve, matcher=fast.Recovery)
    return scale.Reader(cam)


def observation(frame, timestamp, value, attempted, switched):
    pair = value.pair
    step = value.step
    h = (
        digest(capture.pack(pair.tracks).astype("<f8", copy=False).tobytes())
        if pair is not None
        else None
    )
    return dict(
        frame=frame,
        stamp_us=timestamp,
        accepted=value.accepted,
        reason=value.reason,
        recovery=attempted,
        replaced=switched,
        tracks=value.tracks,
        observations=h,
        supported=pair.status["stereo_inliers"] if value.accepted else 0,
        transform=step.rolling.tolist() if value.accepted else None,
        refinement=step.reason if step else None,
        landmarks=step.landmarks if step else 0,
        long=step.long_tracks if step else 0,
        iterations=step.iterations if step else 0,
    )


def sequence(frames, cam, method):
    cv.setRNGSeed(86)
    setup = perf_counter_ns()
    instance = reader(cam, method)
    elapsed = perf_counter_ns() - setup
    rows = []
    times = []
    previous_number = None
    for index, (number, stamp, view) in enumerate(frames):
        if previous_number is not None and number != previous_number + 1:
            raise ValueError("unacknowledged image gap")
        a, b = getattr(instance, "attempts", 0), getattr(instance, "substitutions", 0)
        start = perf_counter_ns()
        result = instance.update(index, stamp * 1000, view)
        times.append(perf_counter_ns() - start)
        rows.append(
            observation(
                number,
                stamp,
                result,
                getattr(instance, "attempts", 0) - a,
                getattr(instance, "substitutions", 0) - b,
            )
        )
        previous_number = number
    if len(rows) < 2 or rows[0]["reason"] != "initial":
        raise ValueError("missing initialization")
    return rows, dict(setup_ns=elapsed, update_ns=times)


def write(path, blob, verify=False):
    if verify:
        if path.read_bytes() != blob:
            raise ValueError("changed " + path.name)
    else:
        seal(path, blob)
    return digest(blob)


def artifact(folder, number, method):
    return folder / f"{number:02d}-{method}.json"


def load(folder, r, method):
    data = artifact(folder, r.number, method).read_bytes()
    obj = parse(data)
    rows = obj["observations"]
    if (
        canonical(obj) != data
        or obj["identity"] != identity(r)
        or obj["method"] != method
        or len(rows) != r.last - r.first + 1
        or rows[0]["reason"] != "initial"
    ):
        raise ValueError("wrong stereo record")
    for i, row in enumerate(rows):
        if (
            row["frame"] != r.first + i
            or row["accepted"] != (row["transform"] is not None)
            or row["recovery"] not in (0, 1)
            or row["replaced"] not in (0, 1)
            or row["replaced"] > row["recovery"]
            or (method == "reference" and row["recovery"])
        ):
            raise ValueError("inconsistent stereo interval")
    return rows, digest(data)


def record(root, folder, number, method, verify=False):
    opencv.serial()
    r = route(number)
    result, _ = sequence(r.frames(root), devon.CAMERA, method)
    blob = canonical(dict(method=method, identity=identity(r), observations=result))
    key = write(artifact(folder, number, method), blob, verify)
    _, check = load(folder, r, method)
    if key != check:
        raise ValueError("changed observation")
    return key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("numbers", nargs="+", type=int, choices=ALL)
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    for number in args.numbers:
        for method in (args.method,) if args.method else METHODS:
            h = record(args.root, args.folder, number, method, args.verify)
            print(number, method, h, flush=True)


if __name__ == "__main__":
    main()
