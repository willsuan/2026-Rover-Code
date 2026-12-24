"""Check the streaming model against held-out batches and time complete pixel updates."""

from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2
import numpy as np

from rover_replay.records import canonical, digest, seal
from . import (
    archive as A,
    cohort as T,
    evidence as E,
    evaluate as D,
    fusion as F,
    online as R,
    scene as C,
)


def timing(ns):
    a = np.asarray(ns, dtype=float) / 1.0e6
    return {
        **D.stats(a),
        "over_20ms": int((a >= 20).sum()),
        "over_100ms": int((a >= 100).sum()),
    }


def differences(b, prediction, output):
    pose = np.array([[z.pose.x, z.pose.y, z.pose.yaw] for z in output])
    values = (
        (prediction.velocity[0], np.array([z.velocity for z in output])),
        (prediction.scale[0], np.array([z.scale for z in output])),
        (prediction.weights[0], np.array([z.weights for z in output])),
        (prediction.track(b)[0], pose),
    )
    high = []
    for a, x in values:
        high.append(float(np.max(np.abs(a - x))))
    if (
        not np.isfinite(high).all()
        or (np.array(high) > [2e-5, 2e-5, 1.0e-4, 2e-5]).any()
    ):
        raise ValueError(f"streaming disagreement {high}")
    return high


def verify_panel(panel, layout, suite, clock):
    view = panel.view(layout)
    b = E.encode(view, suite.local)
    model = suite.models[F.PRIMARY]
    expected = model(b)
    worst = np.zeros(4)
    for i in range(len(panel.rows)):
        stream = R.Reader(layout, F.PRIMARY, model)
        records = []
        for j in range(C.COUNT):
            commands = tuple(view.rates.u[i, j].tolist())
            speeds = tuple(view.rates.wheels[i, j].tolist())
            turn = float(b.omega[i, j])
            start = perf_counter_ns()
            step = stream.feed(
                j + 1, commands, speeds, turn, view.images[i, j], view.quality[i, j]
            )
            clock.append(perf_counter_ns() - start)
            records.append(step)
        prediction = F.Prediction(
            expected.velocity[i : i + 1],
            expected.weights[i : i + 1],
            expected.scale[i : i + 1],
        )
        worst = np.maximum(
            worst, differences(b.take(slice(i, i + 1)), prediction, records)
        )
    return dict(intervals=int(np.prod(b.omega.shape)), maximum=worst.tolist())


def pixel_runs(root, name, suite, pilot, times):
    repo = A.repository(root, name, pilot=pilot)
    model = suite.models[F.PRIMARY]
    ids = (
        [0]
        if pilot
        else np.arange(0, repo.recipe["groups"], repo.recipe["groups"] // 16).tolist()
    )
    results = []
    for i in ids:
        row, tape = next(repo.read(index=i))
        c = C.draw(repo.recipe["seed"], name, i)
        sample, _ = C.acquire(c)
        if (
            C.identify(
                [a for x in sample.frames if x is not None for a in (x.left, x.right)]
            )
            != row["exposures"]
        ):
            raise ValueError("different raw stereo")
        track = R.Track(
            "none", F.PRIMARY, C.MOUNT, sample.start_up, sample.frames[0], model
        )
        poses = []
        for j in range(C.COUNT):
            begin = j * 5
            start = perf_counter_ns()
            reading = track.update(
                j + 1,
                sample.command[begin : begin + 5],
                None,
                sample.gyro[begin : begin + 6],
                sample.frames[j + 1],
            )
            elapsed = perf_counter_ns() - start
            times[
                "complete" if j not in c.dropped and j + 1 not in c.dropped else "gap"
            ].append(elapsed)
            for a, x in (
                (reading.summary, tape["raw"][j, [0, 1, 8]]),
                (reading.optical.solutions, tape["images"][j]),
                (reading.optical.quality, tape["quality"][j]),
            ):
                if not np.array_equal(a, x):
                    raise ValueError("mismatched exposure update")
            p = reading.motion.pose
            poses.append([p.x, p.y, p.yaw])
        results.append(dict(index=i, poses=C.identify([np.array(poses)])))
    return dict(source=repo.inventory()[1], replays=results)


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "prior", "models", "comparison"):
        p.add_argument(k, type=Path)
    p.add_argument("--parts", nargs="+", choices=C.EVAL, default=C.EVAL)
    p.add_argument("--pixels", action="store_true")
    p.add_argument("--timing", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if len(set(a.parts)) != len(a.parts):
        p.error("repeated partition")
    suite = D.Suite.load(
        a.prior, a.models, T.sources(a.root, pilot=a.pilot), pilot=a.pilot
    )
    if suite.local.key != R.local_identity():
        raise ValueError("wrong local model")
    times = defaultdict(list)
    results = {}
    for k in a.parts:
        if a.pixels:
            results[k] = pixel_runs(a.root, k, suite, a.pilot, times)
        else:
            panel = T.load(a.root, (k,), pilot=a.pilot)
            results[k] = dict(
                source=panel.identities[k],
                scores={m: verify_panel(panel, m, suite, times[m]) for m in E.MODES},
            )
        print(k, flush=True)
    record = dict(
        format="stereo-stream-1",
        pilot=a.pilot,
        pixels=a.pixels,
        models=suite.keys,
        results=results,
    )
    record["code"] = {
        m.__name__: digest(Path(m.__file__).read_bytes()) for m in (R, R.L, D)
    }
    record["code"]["bench"] = digest(Path(__file__).read_bytes())
    raw = canonical(record) + b"\n"
    if a.verify:
        if raw != a.comparison.read_bytes():
            raise ValueError("different online replay")
    else:
        seal(a.comparison, raw)
    print(digest(raw))
    report = dict(
        comparison=digest(raw),
        machine=platform.machine(),
        python=platform.python_version(),
        opencv=cv2.__version__,
        numpy=np.__version__,
        elapsed_ms={k: timing(t) for k, t in times.items()},
    )
    if a.timing:
        seal(a.timing, canonical(report) + b"\n")
    print(report)


if __name__ == "__main__":
    main()
