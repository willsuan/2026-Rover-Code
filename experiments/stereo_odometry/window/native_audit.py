"""Compare each native update with the original solver and its frozen real replay."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import platform

import cv2 as cv
import numpy as np
from rover_replay.records import canonical, digest
from study_io import opencv

from .. import devon
from . import (
    bundle,
    capture,
    match_audit as check,
    native,
    replay,
    source,
    tracker,
    stream,
)


class Difference:
    def __init__(self):
        self.step = self.origin = self.median = 0.0
        self.reset()

    def reset(self):
        self.chain = {name: [np.eye(4), np.eye(4)] for name in ("relative", "rolling")}

    def update(self, a, b):
        for key in ("reason", "poses", "long_tracks", "landmarks", "iterations"):
            if getattr(a, key) != getattr(b, key):
                raise ValueError("changed window decision: " + key)
        for key in ("before", "after"):
            x, y = getattr(a, key), getattr(b, key)
            if not np.isfinite(x) or not np.isfinite(y):
                raise ValueError("invalid median")
            self.median = max(self.median, abs(x - y))
        for method, poses in self.chain.items():
            x, y = getattr(a, method), getattr(b, method)
            if (x is None) != (y is None):
                raise ValueError("changed coverage")
            if x is None:
                poses[:] = [np.eye(4), np.eye(4)]
                continue
            poses[0] = poses[0] @ x
            poses[1] = poses[1] @ y
            delta = float(np.max(abs(x - y)))
            origin = float(np.max(abs(poses[0] - poses[1])))
            if not np.isfinite(delta + origin) or delta > 1.0e-6 or origin > 1.0e-5:
                raise ValueError("changed stereo increment or path")
            self.step = max(self.step, delta)
            self.origin = max(self.origin, origin)

    def bounds(self):
        return dict(increment=self.step, origin=self.origin, median_px=self.median)


def same(ref, x):
    for key in (
        "reason",
        "poses",
        "long_tracks",
        "landmarks",
        "iterations",
        "before",
        "after",
    ):
        if getattr(x, key) != ref[key]:
            raise ValueError("changed reference step")
    for k in ("relative", "rolling"):
        if not np.array_equal(getattr(x, k), ref[k]):
            raise ValueError("changed reference pose")


def update(h, x):
    h.update(
        canonical(
            [
                x.reason,
                x.poses,
                x.long_tracks,
                x.landmarks,
                x.iterations,
                x.before,
                x.after,
            ]
        )
    )
    for k in (x.relative, x.rolling):
        h.update(b"missing" if k is None else k.astype("<f8", copy=False).tobytes())


def audit(cam, pairs, rows, progress=None):
    def reader(solver):
        return tracker.Tracker(
            cam, stream.WIDTH, stream.RATIO, stream.ITERATIONS, solver=solver
        )

    old, fast = reader(bundle.solve), reader(native.solve)
    clock = []
    stats = Difference()
    signal = hashlib.sha256()
    for i, (pair, ref) in enumerate(zip(pairs, rows, strict=True), 1):
        ns = {}
        x, y = check.both(
            ns, "solver", i, lambda: old.update(pair), lambda: fast.update(pair)
        )
        if pair.index != ref["index"]:
            raise ValueError("different increment")
        same(ref, x)
        stats.update(x, y)
        update(signal, y)
        if x.rolling is not None:
            clock.append(ns)
        if progress and i % 100 == 0:
            progress(i)
    return dict(
        rows=len(rows),
        accepted=len(clock),
        worst=stats.bounds(),
        values=signal.hexdigest(),
    ), clock


def run(root, number, folder, result, out, timing, verify=False, progress=None):
    import _stereo_window as kernel

    opencv.serial()
    cv.setRNGSeed(86)
    pairs, key = capture.load(root, number, folder)
    raw = result.read_bytes()
    doc = replay.open_result(folder, number, pairs, key, raw)
    if (doc["width"], doc["ratio"], doc["iterations"], doc["measurement"]) != (
        stream.WIDTH,
        stream.RATIO,
        stream.ITERATIONS,
        "original",
    ):
        raise ValueError("wrong comparison")
    summary, ns = audit(devon.CAMERA, pairs, doc["rows"], progress)
    code = capture.files(native, bundle, tracker, stream, check)
    code["driver"] = digest(Path(__file__).read_bytes())
    code["kernel"] = digest(Path(kernel.__file__).read_bytes())
    record = capture.record(
        out,
        dict(
            format="stereo-elimination-audit-1",
            scope="recorded",
            number=number,
            capture=key,
            reference=digest(raw),
            code=code,
            **summary,
        ),
        verify,
    )
    capture.record(
        timing,
        dict(
            format="stereo-elimination-time-1",
            source=record,
            ns=ns,
            opencv=opencv.verify(),
            machine=platform.machine(),
            numpy=np.__version__,
            summary={k: check.costs([r[k] for r in ns]) for k in sorted(ns[0])},
        ),
        False,
    )
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("number", type=int, choices=source.DEVELOPMENT + source.RESERVED)
    for k in ("folder", "result", "out", "timing"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda n: print(n, flush=True)))


if __name__ == "__main__":
    main()
