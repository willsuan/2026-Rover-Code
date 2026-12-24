"""Time paired updates and check all streamed outputs against the batch reference."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns
import platform

import cv2
import numpy as np

from rover_replay.records import canonical, digest, seal
from wheel_localization import signals
from visual_motion import (
    evidence,
    evaluate as stats,
    fusion,
    online as previous,
    profile,
    scene,
)
from . import (
    corpus,
    evaluate,
    generate,
    inputs,
    native,
    online,
    observer,
    plane,
)


METHODS = ("stereo", "mono", "native", "dual")
SEQUENCE = (0, 1, 3, 2)
METRICS = {"velocity": 2e-5, "weights": 1.0e-4, "scale": 2e-5, "pose": 2e-5}


def order(index):
    # Balanced first-order carryover. Every pair of unlike methods occurs once
    # across four orders, and each method takes each ordinal position once.
    return tuple(METHODS[(k + index) % len(METHODS)] for k in SEQUENCE)


def pictures(pair):
    return (None, None) if pair is None else (pair.left, pair.right)


def expected(data, models):
    values = {}
    for key, net in models.items():
        view = data.view(key)
        values[key] = (view.mask[..., 1:], net(view))
    x = data.raw
    r = x["raw"]
    rates = signals.Evidence(
        "none", r[..., :2], np.empty((*r.shape[:-1], 0), "f4"), r[..., 2]
    )
    view = evidence.View(rates, x["images"], x["quality"])
    b = evidence.prepare(view, inputs.local()(rates))
    values["stereo"] = (b.valid[..., 1:], profile.load()[0](b))
    outputs = {}
    for key, (allowed, z) in values.items():
        outputs[key] = dict(
            available=allowed,
            velocity=z.velocity,
            scale=z.scale,
            weights=z.weights,
            pose=z.track(b),
        )
    outputs["native"] = outputs["mono"]
    return outputs


def collect(history):
    return dict(
        available=np.asarray([x.available for x in history]),
        velocity=np.asarray([x.velocity for x in history]),
        weights=np.asarray([x.weights for x in history]),
        scale=np.asarray(
            [
                x.scale if isinstance(x, previous.Motion) else x.estimated_error_mps
                for x in history
            ]
        ),
        pose=np.asarray([(x.pose.x, x.pose.y, x.pose.yaw) for x in history]),
    )


def compare(reference, current):
    if (
        set(reference) != set(current)
        or any(current[k].shape != v.shape for k, v in reference.items())
        or not np.array_equal(current["available"], reference["available"])
    ):
        raise ValueError("availability or shape mismatch")
    result = {}
    for key, tol in METRICS.items():
        high = float(np.max(np.abs(reference[key] - current[key])))
        if not np.isfinite(high) or high > tol:
            raise ValueError(f"streaming {key} differs by {high}")
        result[key] = high
    return result


def sample(part, i, data, pilot):
    c = generate.draw(generate.PILOT if pilot else generate.SEED, part, i)
    a, trace = scene.acquire(c)
    physics = scene.identify(
        [a.wheel, a.gyro, a.start_up, a.command, *vars(trace).values()]
    )
    photos = scene.identify(
        [v for im in a.frames if im is not None for v in pictures(im)]
    )
    if physics != data.identities[i] or photos != data.photos[i]:
        raise ValueError("different source trajectory or images")
    return a


def replay(a, models, times, drive):
    baseline, mount = profile.load()
    head = a.frames[0]
    left, right = pictures(head)
    readers = {
        "stereo": previous.Track(
            "none", fusion.PRIMARY, mount, a.start_up, head, baseline
        ),
        "mono": online.Stream(models["mono"], a.start_up, left),
        "native": online.Stream(
            models["mono"], a.start_up, left, geometry=native.Native
        ),
        "dual": online.Stream(
            models["dual"], a.start_up, left, right, geometry=native.Native
        ),
    }
    records = {key: [] for key in readers}
    for j, frame in enumerate(a.frames[1:]):
        label = "paired" if frame is not None and a.frames[j] is not None else "gap"
        start = j * 5
        commands = a.command[start : start + 5]
        rates = a.gyro[start : start + 6]
        left, right = pictures(frame)
        index = j + 1
        for key in order(drive * scene.COUNT + j):
            args = (
                (index, commands, None, rates, frame)
                if key == "stereo"
                else (index, commands, rates, left, right if key == "dual" else None)
            )
            update = readers[key].update
            t = perf_counter_ns()
            result = update(*args)
            dt = perf_counter_ns() - t
            times[label][key].append(dt)
            records[key].append(result)
    return records


def check(data, i, predictions, records):
    for j, z in enumerate(records["stereo"]):
        for k, value in (
            ("raw", z.summary),
            ("images", z.optical.solutions),
            ("quality", z.optical.quality),
        ):
            if not np.array_equal(value, data.raw[k][i, j]):
                raise ValueError(f"changed stereo measurement {k} at {j}")
    reference_reasons = [x.ground_reason for x in records["mono"]]
    summary = {}
    exact = {}
    for key, history in records.items():
        if key == "stereo":
            history = [x.motion for x in history]
        else:
            if reference_reasons != [
                x.ground_reason for x in history
            ] or not np.array_equal(
                data.raw["ground"][i], np.asarray([x.ground for x in history])
            ):
                raise ValueError(f"changed ground measurements in {key}")
        now = collect(history)
        high = compare({k: v[i] for k, v in predictions[key].items()}, now)
        exact[key] = scene.identify(list(now.values()))
        summary[key] = dict(maximum=high, outputs=exact[key])
    if exact["mono"] != exact["native"]:
        raise ValueError("native and reference single-camera streams differ")
    return dict(index=i, methods=summary, failures=reference_reasons)


def summarize(ns):
    rows = {}
    for group, timers in ns.items():
        if set(timers) != set(METHODS) or len({len(x) for x in timers.values()}) != 1:
            raise ValueError("incomplete timing comparison")
        row = {}
        for key, x in timers.items():
            ms = np.asarray(x, dtype=float) / 1e6
            if (ms <= 0).any():
                raise ValueError("invalid time")
            row[key] = dict(
                **stats.stats(ms),
                over_20ms=int((ms >= 20).sum()),
                over_100ms=int((ms >= 100).sum()),
            )
        row["reference_ms_over_native_ms"] = stats.stats(
            np.asarray(timers["mono"]) / np.asarray(timers["native"])
        )
        rows[group] = row
    return rows


def main():
    import _ground_alignment as plugin

    p = argparse.ArgumentParser(description=__doc__)
    for s in ("root", "models", "selection", "report"):
        p.add_argument(s, type=Path)
    p.add_argument("--timing", type=Path)
    p.add_argument("--parts", nargs="+", choices=generate.EVAL, default=generate.EVAL)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if len(set(a.parts)) != len(a.parts):
        p.error("repeated experiment part")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    _, models, choice = evaluate.suite(a.root, a.models, a.pilot)
    if choice != a.selection.read_bytes():
        raise ValueError("different development selection")
    timers = defaultdict(lambda: defaultdict(list))
    results = {}
    drive = 0
    for part in a.parts:
        data = corpus.load(a.root, (part,), pilot=a.pilot)
        pred = expected(data, models)
        n = len(data.truth)
        used = []
        for i in range(0, n, n if a.pilot else n // 16):
            readings = sample(part, i, data, a.pilot)
            history = replay(readings, models, timers, drive)
            used.append(check(data, i, pred, history))
            drive += 1
        results[part] = dict(source=data.keys[part], drives=used)
        print(part, drive, flush=True)
    code = {
        m.__name__: digest(Path(m.__file__).read_bytes())
        for m in (previous, online, observer, plane, native, plugin)
    }
    code["bench"] = digest(Path(__file__).read_bytes())
    record = dict(
        format="ground-stream-1",
        scope="synthetic",
        pilot=a.pilot,
        models={k: v.key for k, v in models.items()},
        choice=digest(choice),
        code=code,
        results=results,
    )
    raw = canonical(record) + b"\n"
    if a.verify:
        if raw != a.report.read_bytes():
            raise ValueError("changed pixel replay")
    else:
        seal(a.report, raw)
    speed = dict(
        report=digest(raw),
        machine=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        opencv=cv2.__version__,
        elapsed_ms=summarize(timers),
    )
    if a.timing:
        seal(a.timing, canonical(speed) + b"\n")
    print(digest(raw))
    print(speed)


if __name__ == "__main__":
    main()
