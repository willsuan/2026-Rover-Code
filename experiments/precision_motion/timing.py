"""Time paired replays in opposite orders. Require reproducible pose traces."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2
import numpy as np

from ground_motion import native
from keyframe_motion import cohort, timing as earlier
from progress_response import profile
from rover_replay.records import digest
from study_io import opencv
from visual_motion import scene
from . import capture, dataset, evaluate, matched, online, select


def measure(name, model, sensors):
    if name == "targeted":
        return earlier.measure(name, model, sensors)
    if name != "selected":
        raise ValueError("unknown timing reader")
    start = perf_counter_ns()
    tracker = online.Tracker(model, sensors.start_up, sensors.frames[0])
    initial = perf_counter_ns() - start
    times = [("initial", initial)]
    poses = []
    for i in range(1, scene.COUNT + 1):
        j = (i - 1) * scene.E.BLOCK
        cmds = sensors.command[j : j + scene.E.BLOCK]
        rates = sensors.gyro[j : j + scene.E.BLOCK + 1]
        frame = sensors.frames[i] if i % 2 == 0 else None
        start = perf_counter_ns()
        obs, _, _ = tracker.update(i, cmds, rates, frame)
        elapsed = perf_counter_ns() - start
        poses.append(obs.pose)
        times.append((obs.reason, elapsed))
    return np.stack(poses), times


def check(expected, got):
    if got.shape != expected.shape or got.shape != (scene.COUNT, 3):
        raise ValueError("missing timed position")
    err = abs(expected - got)
    if not np.isfinite(err).all() or err.max() > 1e-5:
        raise ValueError("timed replay differs " + str(err.max()))
    return dict(positions=scene.identify([got]), worst=float(err.max()))


def order(index, reverse):
    return earlier.METHODS[::-1] if (index + int(reverse)) % 2 else earlier.METHODS


def summarize(samples):
    result = earlier.report(samples)
    for method in earlier.METHODS:
        row = result["methods"][method]
        row["updates"] = earlier.durations(
            [t * 1e-6 for side in samples for _, t in side[method][1:]]
        )
    return result


def run(source, models, scores, out, latency, verify=False, progress=None):
    import _ground_alignment

    opencv.serial()
    cv2.setRNGSeed(30)
    selected, readers, key = select.read(source, models)
    targets = {"selected": readers[selected], "targeted": profile.load().observer}
    report_key, doc, index, arrays = evaluate.read(scores, source.pilot, selected, key)
    times, rows = [], []
    with arrays:
        desired = {
            "selected": arrays["pose_" + selected],
            "targeted": arrays["pose_targeted"],
        }
    for packet in matched.regenerate(source, doc, index, glare=False):
        if not rows:
            for name in earlier.METHODS:
                measure(name, targets[name], packet.sensors)
        timed, checks = {}, {}
        for name in order(len(rows), verify):
            result, timed[name] = measure(name, targets[name], packet.sensors)
            checks[name] = check(desired[name][packet.index], result)
        times.append(timed)
        rows.append(
            dict(
                index=packet.index,
                part=packet.row["part"],
                full=packet.row["full"],
                motion=packet.row["motion"],
                checks=checks,
            )
        )
        if progress and len(rows) % 16 == 0:
            progress(len(rows))
    record = dict(
        format="precision-timed-1",
        scope="synthetic",
        pilot=source.pilot,
        score=report_key,
        selection=key,
        selected=selected,
        reference=profile.PROFILE,
        driver=digest(Path(__file__).read_bytes()),
        native=digest(Path(_ground_alignment.__file__).read_bytes()),
        modules=cohort.software(online, earlier.dual, earlier, native, matched),
        rows=rows,
    )
    output = cohort.store(out, record, verify)
    data = dict(
        format="precision-latency-1",
        scope="synthetic",
        pilot=source.pilot,
        positions=output,
        machine=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        parallel=opencv.verify(),
        reversed=verify,
        first=[order(i, verify)[0] for i in range(len(rows))],
        ns=times,
        summary=summarize(times),
    )
    cohort.store(latency, data, False)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    capture.arguments(parser)
    for key in ("models", "scores", "out", "latency"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    print(
        run(
            dataset.Source(capture.paths(a), a.pilot),
            a.models,
            a.scores,
            a.out,
            a.latency,
            a.verify,
            lambda n: print(n, flush=True),
        )
    )


if __name__ == "__main__":
    main()
