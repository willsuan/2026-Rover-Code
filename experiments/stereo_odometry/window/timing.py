"""Paired full stereo tracking time, with a numerical check on every timed call."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2 as cv
import numpy as np
from rover_replay.records import canonical, digest
from study_io import opencv

from .. import descriptors, sparse, motion, pipeline, refine, devon
from . import (
    bundle,
    capture,
    fast,
    landmarks,
    match_audit,
    native,
    native_audit,
    source,
    stream,
    tracker,
)

ARMS = ("reference", "masked", "sparse", "both")
CLIP = 16


def path(cam, arm):
    if arm not in ARMS:
        raise ValueError("unknown observer")
    detector = fast.Recovery if arm in ("masked", "both") else descriptors.Recovery
    optimizer = native.solve if arm in ("sparse", "both") else bundle.solve
    return stream.Reader(cam, solver=optimizer, matcher=detector)


def clips(frames, n, count=CLIP):
    if n < 4 * (count + 1) or count < 1:
        raise ValueError("too few frames")
    starts = np.linspace(0, n - count - 1, 4, dtype=int).tolist()
    selected = []
    i = -1
    for i, frame in enumerate(frames):
        if selected or i in starts:
            selected.append(frame)
            if len(selected) == count + 1:
                yield selected
                selected = []
        if i >= n:
            raise ValueError("extra frames")
    if selected or i + 1 != n:
        raise ValueError("incomplete route")


def single(values, arm):
    observer = path(values[0][-1].camera, arm)
    record = []
    ns = []
    cv.setRNGSeed(86)
    for i, (_, stamp, view) in enumerate(values):
        start = perf_counter_ns()
        r = observer.update(i, stamp * 1000, view)
        ns.append(perf_counter_ns() - start)
        record.append(r)
    return record, ns


def verify(values, reference, trial):
    diff = native_audit.Difference()
    identity = hashlib.sha256()
    for row, ref, s in zip(values, reference, trial, strict=True):
        if (
            s.reason != ref.reason
            or s.tracks != ref.tracks
            or (s.pair is None) != (ref.pair is None)
            or (s.step is None) != (ref.step is None)
        ):
            raise ValueError("stereo coverage changed")
        identity.update(canonical([row[0], row[1], s.reason, s.tracks]))
        if s.pair is None:
            diff.reset()
            continue
        if s.pair.status != ref.pair.status:
            raise ValueError("different geometric test")
        match_audit.compare(capture.pack(ref.pair.tracks), capture.pack(s.pair.tracks))
        identity.update(canonical(s.pair.status))
        identity.update(capture.pack(s.pair.tracks).astype("<f8", copy=False).tobytes())
        diff.update(ref.step, s.step)
        native_audit.update(identity, s.step)
    return dict(output=identity.hexdigest(), worst=diff.bounds())


def trial(values, order):
    methods = ARMS[order:] + ARMS[:order]
    if len(values) < 5 or not 0 <= order < len(ARMS):
        raise ValueError("timing order")
    for name in methods:
        single(values[:5], name)
    rows = {}
    elapsed = {}
    for name in methods:
        rows[name], elapsed[name] = single(values, name)
    doc = dict(
        first=values[0][0],
        last=values[-1][0],
        order=list(methods),
        outputs={k: verify(values, rows["reference"], v) for k, v in rows.items()},
        accepted=sum(x.accepted for x in rows["reference"]),
    )
    return doc, elapsed


def report(rows):
    summary = {}
    total = {}
    for name in ARMS:
        first = [r[name][0] for r in rows]
        ms = [v for r in rows for v in r[name][1:]]
        total[name] = [sum(r[name]) for r in rows]
        summary[name] = dict(
            initial=match_audit.costs(first),
            steps=match_audit.costs(ms),
            clip=match_audit.costs(total[name]),
            over_66ms=sum(t * 15 >= 1_000_000_000 for t in ms),
            over_100ms=sum(t >= 100_000_000 for t in ms),
            over_200ms=sum(t >= 200_000_000 for t in ms),
            mean_per_increment_ms=sum(total[name]) * 1.0e-6 / len(ms),
        )
    return dict(
        paths=summary,
        ratios={
            k: float(np.median(np.divide(total["reference"], v)))
            for k, v in total.items()
        },
        faster={
            k: int(np.sum(np.less(v, total["reference"]))) for k, v in total.items()
        },
    )


def run(root, out, timing, *, pilot=False, verify_only=False, progress=None):
    import _stereo_window as kernel

    opencv.serial()
    records = []
    times = []
    routes = []
    for number in (22,) if pilot else source.DEVELOPMENT + source.RESERVED:
        route = source.resolve(number)
        routes.append(asdict(route))
        for i, block in enumerate(
            clips(route.frames(root), route.last - route.first + 1)
        ):
            doc, elapsed = trial(block, i)
            records.append(dict(number=number, **doc))
            times.append(elapsed)
            if progress:
                progress(number, i)
    doc = dict(
        format="stereo-observer-check-1",
        scope="recorded",
        pilot=pilot,
        clip=CLIP,
        routes=routes,
        code=capture.files(
            kernel,
            stream,
            native,
            native_audit,
            fast,
            match_audit,
            bundle,
            landmarks,
            tracker,
            capture,
            source,
            descriptors,
            sparse,
            motion,
            pipeline,
            refine,
            devon,
        ),
        driver=digest(Path(__file__).read_bytes()),
        rows=records,
    )
    key = capture.record(out, doc, verify_only)
    capture.record(
        timing,
        dict(
            format="stereo-observer-time-1",
            source=key,
            scope="recorded",
            pilot=pilot,
            opencv=opencv.verify(),
            machine=platform.machine(),
            python=platform.python_version(),
            numpy=np.__version__,
            ns=times,
            summary=report(times),
        ),
        False,
    )
    return key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out", "timing"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", dest="verify_only", action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda n, i: print(n, i, flush=True)))


if __name__ == "__main__":
    main()
