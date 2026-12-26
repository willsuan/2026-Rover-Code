"""Compare alternative camera execution paths on fresh, byte-matched inputs."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import cv2 as cv
import numpy as np
from active_grasp import summary
from grasp_revisit import recording
from grip_recourse import trial as T
from grip_recourse.bench import timed, describe
from rover_replay.records import canonical, digest, natural

from . import reader as K

SIZES = dict(matched=48, appearance=48, negative=24, small=48)


def fixture(part, i, pilot):
    natural(i, 0, (4 if pilot else SIZES[part]) - 1)
    seed = (1292120000 if pilot else 1292100000) + 1000 * list(SIZES).index(part) + i
    index = 3 * i if part == "negative" and not pilot else i
    return replace(T.fixture(part, index, pilot), seed=seed)


def same(reference, scene):
    if (
        reference.source != scene.source
        or reference.poses != scene.poses
        or reference.bank != scene.bank
    ):
        raise ValueError("different observed grip, template or envelope")
    for key in ("state", "actions", "obstacles"):
        original = getattr(reference, key)
        current = getattr(scene, key)
        if (
            current.shape != original.shape
            or current.dtype != original.dtype
            or original.tobytes() != current.tobytes()
        ):
            raise ValueError("different numeric camera " + key)


def plan(views, b, q, mode):
    scene = K.observe(*views, b, mode)
    selection = K.R.choose(scene, q, b.model, "projected") if scene.bank else None
    return scene, selection


def decisions(scene, chosen, b, q):
    records = {}
    if scene.bank:
        for key in K.R.MODES:
            option = (
                chosen if key == "projected" else K.R.choose(scene, q, b.model, key)
            )
            records[key] = dict(
                estimate=option.record(), command=T.command(option.release)
            )
    return canonical(records)


def compare(views, b, q, i, *, verify):
    order = K.MODES
    n = i % len(order)
    outputs = {}
    time = {}
    for mode in order[n:] + order[:n]:
        if verify:
            outputs[mode] = plan(views, b, q, mode)
        else:
            outputs[mode], time[mode] = timed(lambda: plan(views, b, q, mode))
    original, first = outputs["reference"]
    expected = decisions(original, first, b, q)
    for mode in K.MODES[1:]:
        scene, selected = outputs[mode]
        same(original, scene)
        if decisions(scene, selected, b, q) != expected:
            raise ValueError("different measured release proposal")
    arrays = {
        k: digest(getattr(original, k).tobytes())
        for k in ("state", "actions", "obstacles")
    }
    return dict(
        capture=digest(canonical(views[0])),
        marker_mm=q.tolist(),
        grip=recording.describe(original.source),
        choices=digest(expected),
        arrays=arrays,
        bank=[T.command(v) for v in original.bank],
        poses=[dict(offset=delta, pick=asdict(p)) for delta, p in original.poses],
    ), time


def timing(times):
    values = {k: np.stack([v[k] for v in times]) for k in K.MODES}
    results = {}
    for k, data in values.items():
        result = describe(data)
        if k != "reference":
            delta = data - values["reference"]
            result["minus_reference"] = {
                key: summary.estimate(delta[:, i], percent=False)
                for i, key in enumerate(("cpu_ms", "wall_ms"))
            }
        results[k] = result
    return results


def measure(b, pilot, verify):
    views = T.cameras(fixture("matched", 0, pilot), "matched")["nominal"]
    compare(views, b, np.array([0.0, 0.0]), 0, verify=verify)
    groups = {}
    clocks = {}
    for part, n in SIZES.items():
        records = {k: [] for k in T.conditions(part)}
        times = {k: [] for k in records}
        for i in range(4 if pilot else n):
            item = fixture(part, i, pilot)
            inputs = T.cameras(item, part)
            for key, views in inputs.items():
                observation, elapsed = compare(
                    views, b, T.marker(item.seed), i, verify=verify
                )
                records[key].append(dict(scene=asdict(item), **observation))
                times[key].append(elapsed)
        for key, rows in records.items():
            group = part if key == "nominal" else f"{part}_{key}"
            groups[group] = dict(
                starts=len(rows),
                proposed=sum(x["grip"]["proposed"] for x in rows),
                nine=sum(x["grip"]["frames"] == 9 for x in rows),
                records=rows,
            )
            if not verify:
                clocks[group] = timing(times[key])
            print(group, len(rows), groups[group]["proposed"], flush=True)
    return groups, clocks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.arguments(p)
    a = p.parse_args()
    cv.setNumThreads(1)
    b = K.E.Readers.load()
    groups, times = measure(b, a.pilot, a.verify)
    result = dict(
        format="camera-runtime-equivalence-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        opencv=cv.__version__,
        numpy=np.__version__,
        calibration=b.key,
        profile=K.E.PROFILE,
        sources={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (T, K, K.R, K.E, K.P, K.S, K.M)
        },
        study=digest(Path(__file__).read_bytes()),
        models=T.A.code(),
        methods=list(K.MODES),
        groups=groups,
    )
    key = recording.save(a.root / "report.json", canonical(result) + b"\n", a.verify)
    print(key)
    if not a.verify:
        clock = dict(
            format="camera-runtime-timing-v1",
            scope="synthetic",
            approval=False,
            pilot=a.pilot,
            report=key,
            groups=times,
        )
        print(recording.save(a.root / "timing.json", canonical(clock) + b"\n", False))


if __name__ == "__main__":
    main()
