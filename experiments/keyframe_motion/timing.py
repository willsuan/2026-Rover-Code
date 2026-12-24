"""Counterbalanced measurement from in-memory sensors to position at every slot."""

from __future__ import annotations
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns
import argparse
import platform

import cv2
import numpy as np

from ground_motion import online as dual, native
from progress_response import profile
from rover_replay.records import digest, canonical, seal
from study_io import opencv
from visual_motion import scene as S
from . import cohort as C, capture, select, online

METHODS = ("targeted", "selected")


def check(sensors, trace, row):
    def eye(frames):
        return S.identify(
            [v for pair in frames if pair is not None for v in (pair.left, pair.right)]
        )

    truth = S.relative(trace.pose[None, S.E.BLOCK :: S.E.BLOCK], trace.pose[None, 0])[0]
    if (
        row["motion"]
        != S.identify([sensors.start_up, sensors.command, sensors.gyro, truth])
        or eye(sensors.frames[::2]) != row["images"]
        or eye(sensors.frames) != row["full"]
    ):
        raise ValueError("different sensor drive")


def measure(kind, model, sensors):
    fast = kind == "selected"
    first = sensors.frames[0]

    def pair(image):
        return (None, None) if image is None else (image.left, image.right)

    start = perf_counter_ns()
    stream = (
        online.Tracker(sensors.start_up, first, model)
        if fast
        else dual.Stream(model, sensors.start_up, *pair(first), geometry=native.Native)
    )
    initial = perf_counter_ns() - start
    record = [("initial", initial)]
    poses = []
    for i in range(1, S.COUNT + 1):
        j = (i - 1) * S.E.BLOCK
        cmds = sensors.command[j : j + S.E.BLOCK]
        rates = sensors.gyro[j : j + S.E.BLOCK + 1]
        frame = None if fast and i % 2 else sensors.frames[i]
        start = perf_counter_ns()
        if fast:
            obs = stream.update(i, cmds, rates, frame)
        else:
            obs = stream.update(i, cmds, rates, *pair(frame))
        elapsed = perf_counter_ns() - start
        if fast:
            point = obs.pose
            event = obs.reason
        else:
            point = [obs.pose.x, obs.pose.y, obs.pose.yaw]
            event = "missing" if frame is None else "delivered"
        poses.append(point)
        record.append((event, elapsed))
    return np.stack(poses), record


def durations(ms):
    a = np.asarray(ms)
    if (a <= 0).any() or not np.isfinite(a).all():
        raise ValueError("invalid elapsed time")
    return dict(
        n=len(a),
        mean_ms=float(a.mean()),
        median_ms=float(np.median(a)),
        p95_ms=float(np.quantile(a, 0.95)),
        p99_ms=float(np.quantile(a, 0.99)),
        maximum_ms=float(a.max()),
        at20=int((a >= 20).sum()),
        at100=int((a >= 100).sum()),
    )


def report(rows):
    summary = {}
    totals = {}
    for name in METHODS:
        by_type = defaultdict(list)
        total = []
        for pair in rows:
            us = pair[name]
            if len(us) != S.COUNT + 1 or us[0][0] != "initial":
                raise ValueError("missing duration")
            total.append(sum(z[1] for z in us) * 1.0e-6)
            for event, time in us:
                by_type[event].append(time * 1.0e-6)
        totals[name] = np.array(total)
        summary[name] = dict(
            total=durations(total),
            intervals={e: durations(ms) for e, ms in by_type.items()},
        )
    a, b = totals["targeted"], totals["selected"]
    return dict(
        methods=summary,
        median_ratio=float(np.median(a / b)),
        faster=int((b < a).sum()),
        lower=bool(np.median(b) < np.median(a)),
    )


def run(source, folder, out, latency, verify=False, progress=None):
    import _ground_alignment as extension

    opencv.serial()
    cv2.setRNGSeed(30)
    name, readers, key = select.read(source, folder)
    models = {"targeted": profile.load().observer, "selected": readers[name]}
    rows = []
    times = []
    ids = {}
    for part in (*C.C.TEST, "ordinary"):
        repo, items = capture.store(
            source.search, source.pool, source.root, part, source.pilot
        )
        ids[part] = repo.inventory()[1]
        size = 1 if source.pilot else 12 if part == "ordinary" else 6
        keep = set(np.linspace(0, len(items) - 1, size, dtype=int))
        for row, x in repo.read():
            i = row["index"]
            if i not in keep:
                continue
            sensors, trace = S.acquire(items[i].case)
            check(sensors, trace, row)
            if not rows:
                for method in METHODS:
                    measure(method, models[method], sensors)
            order = METHODS if len(rows) % 2 == 0 else METHODS[::-1]
            expected = dict(
                targeted=x["reference"][:, 1, :],
                selected=models["selected"].evaluate(
                    {
                        k: v[None]
                        for k, v in x.items()
                        if k not in ("truth", "reference", "support")
                    }
                )[0][0],
            )
            timed = {}
            values = {}
            for method in order:
                y, timed[method] = measure(method, models[method], sensors)
                err = np.abs(expected[method] - y)
                if not np.isfinite(err).all() or err.max() > 1.0e-5:
                    raise ValueError(
                        "timed replay differs " + str((part, i, method, err.max()))
                    )
                values[method] = dict(positions=S.identify([y]), worst=float(err.max()))
            rows.append(
                dict(
                    part=part, index=i, order=order, motion=row["motion"], values=values
                )
            )
            times.append(timed)
        if progress:
            progress(part, len(rows))
    result = dict(
        format="keyframe-timed-output-1",
        pilot=source.pilot,
        scope="synthetic",
        selection=key,
        selected=name,
        source=ids,
        code=C.software(online, dual, native),
        driver=digest(Path(__file__).read_bytes()),
        native=digest(Path(extension.__file__).read_bytes()),
        reference=profile.PROFILE,
        rows=rows,
    )
    check_key = C.store(out, result, verify)
    data = dict(
        format="keyframe-timing-1",
        source=check_key,
        scope="synthetic",
        pilot=source.pilot,
        machine=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        parallel=opencv.verify(),
        ns=times,
        summary=report(times),
    )
    seal(latency, canonical(data) + b"\n")
    return check_key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("search", "pool", "data", "folder", "out", "latency"):
        p.add_argument(k, type=Path)
    for flag in ("pilot", "verify"):
        p.add_argument("--" + flag, action="store_true")
    a = p.parse_args()

    def progress(part, n):
        print(part, n, flush=True)

    print(
        run(
            C.Source(a.search, a.pool, a.data, a.pilot),
            a.folder,
            a.out,
            a.latency,
            a.verify,
            progress,
        )
    )


if __name__ == "__main__":
    main()
