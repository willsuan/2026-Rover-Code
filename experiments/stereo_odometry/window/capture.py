"""Replay the original descriptor and stereo estimator, retain measurements for paired tests."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter_ns
import io
import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from study_io import opencv
from .. import devon, descriptors, sparse, motion, pipeline, refine
from . import source

BUDGET = 1150
GAP = 3000000


@dataclass(frozen=True)
class Pair:
    index: int
    duration: int
    tracks: sparse.Tracks
    status: dict

    @property
    def pose(self):
        return np.asarray(self.status["transform"]) if self.status["accepted"] else None


def pack(tracks):
    return np.column_stack(
        (
            tracks.left,
            tracks.next_left,
            tracks.disparity,
            tracks.next_disparity,
            tracks.fb,
        )
    )


def unpack(a):
    if a.dtype != np.float64 or a.ndim != 2 or a.shape[1] != 7 or len(a) > BUDGET:
        raise ValueError("invalid tracks")
    return sparse.Tracks(a[:, :2], a[:, 2:4], a[:, 4], a[:, 5], a[:, 6])


def stereo(data):
    result = pipeline.evaluate(devon.CAMERA, data, ("stereo",))["stereo"]
    elapsed = result.pop("solve_ns")
    return result, elapsed


def measure(stream, progress=None):
    previous = None
    last = stamp = -1
    detector = descriptors.Recovery()
    pairs = []
    durations = []
    for i, t, view in stream:
        if view.camera != devon.CAMERA:
            raise ValueError("unexpected camera")
        if previous is not None:
            dt = t - stamp
            if i != last + 1 or dt <= 0:
                raise ValueError("changed capture order")
            if dt > GAP:
                data = unpack(np.empty((0, 7)))
                result = dict(accepted=False, reason="capture_gap")
                match = solve = 0
                detector = descriptors.Recovery()
            else:
                start = perf_counter_ns()
                data = detector(previous, view, budget=BUDGET)
                match = perf_counter_ns() - start
                result, solve = stereo(data)
            pairs.append(Pair(i, dt, data, result))
            durations.append((match, solve))
            if progress and len(pairs) % 100 == 0:
                progress(len(pairs))
        last, stamp, previous = i, t, view
    if not pairs:
        raise ValueError("empty run")
    return pairs, durations


def files(*modules):
    return {m.__name__: digest(Path(m.__file__).read_bytes()) for m in modules}


def recipe(route):
    return dict(
        format="stereo-window-input-1",
        source=devon.SITE,
        scope="recorded",
        route=asdict(route),
        log=devon.HASHES["rover-traverse-logs.zip"],
        camera=asdict(devon.CAMERA),
        limit=BUDGET,
        gap_us=GAP,
        opencv=cv.__version__,
        numpy=np.__version__,
        code=files(devon, descriptors, sparse, motion, pipeline, refine, source),
        capture=digest(Path(__file__).read_bytes()),
    )


def publish(path, raw, verify):
    if verify:
        if path.read_bytes() != raw:
            raise ValueError("different stereo result " + path.name)
    else:
        seal(path, raw)
    return digest(raw)


def record(path, doc, verify):
    return publish(path, canonical(doc) + b"\n", verify)


def run(root, number, folder, timing, verify=False, progress=None):
    opencv.serial()
    cv.setRNGSeed(86)
    route = source.resolve(number)
    destination = folder / str(number)
    pairs, times = measure(route.frames(root), progress)
    buf = io.BytesIO()
    n = route.last - route.first
    if len(pairs) != n:
        raise ValueError("missing stereo pairs")
    np.savez_compressed(
        buf, observations=np.concatenate([pack(p.tracks) for p in pairs])
    )
    archive = publish(destination / "observations.npz", buf.getvalue(), verify)
    rows = [
        dict(index=p.index, dt=p.duration, n=len(p.tracks), result=p.status)
        for p in pairs
    ]
    doc = dict(recipe=recipe(route), measurements=archive, rows=rows)
    key = record(destination / "capture.json", doc, verify)
    record(
        timing,
        dict(
            format="stereo-window-clock-1", source=key, opencv=opencv.verify(), ns=times
        ),
        False,
    )
    return key


def load(root, number, folder, *, recheck=False):
    route = source.resolve(number)
    path = folder / str(number)
    raw = (path / "capture.json").read_bytes()
    doc = parse(raw)
    blob = (path / "observations.npz").read_bytes()
    if (
        doc["recipe"] != recipe(route)
        or doc["measurements"] != digest(blob)
        or len(doc["rows"]) != route.last - route.first
    ):
        raise ValueError("different stereo recording")
    with np.load(io.BytesIO(blob), allow_pickle=False) as a:
        if a.files != ["observations"]:
            raise ValueError("unexpected measurement column")
        obs = a["observations"]
    obs.flags.writeable = False
    pairs = []
    offset = 0
    for i, (dt, row) in enumerate(
        zip(np.diff(route.times(root)), doc["rows"], strict=True), route.first + 1
    ):
        n = row["n"]
        if (
            type(n) is not int
            or not 0 <= n <= BUDGET
            or i != row["index"]
            or row["dt"] != dt
            or (
                dt > GAP
                and (n or row["result"] != {"accepted": False, "reason": "capture_gap"})
            )
        ):
            raise ValueError("altered image interval")
        data = unpack(obs[offset : offset + n])
        if len(data) != n:
            raise ValueError("truncated tracks")
        if recheck and dt <= GAP and stereo(data)[0] != row["result"]:
            raise ValueError("changed stereo solution")
        pairs.append(Pair(i, int(dt), data, row["result"]))
        offset += n
    if offset != len(obs):
        raise ValueError("unused tracks")
    return pairs, digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("number", type=int, choices=source.DEVELOPMENT + source.RESERVED)
    p.add_argument("folder", type=Path)
    p.add_argument("timing", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    print(run(**vars(a), progress=lambda n: print(n, flush=True)))


if __name__ == "__main__":
    main()
