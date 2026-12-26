"""Measure the frozen observers under a moving radiometric stress on both eyes."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import io
from pathlib import Path

import cv2
import numpy as np

from keyframe_motion import cohort, comparison, profile, reference
from rover_replay.records import digest
from study_io import opencv
from visual_motion import scene
from . import capture, dataset, evaluate, matched, observed, online, radius, uncertainty


def saturate(pair, index):
    """Artificial veiling and clipping on synthetic sensor intensities."""
    if type(index) is not int or not 0 <= index <= scene.COUNT:
        raise ValueError("invalid camera clock")
    if pair is None or index in (0, scene.COUNT):
        return pair
    h, w = pair.left.shape
    y, x = np.ogrid[:h, :w]
    t = index / 10.0
    u = ((x + 0.5) / w - 0.14 - 0.72 * t / 5) / 0.23
    v = ((y + 0.5) / h - 0.68 - 0.13 * np.sin(2 * np.pi * t / 2.5)) / 0.25
    lamp = 72 + 295 * np.exp(-0.5 * (u * u + v * v))
    level = np.sin(np.pi * t / 5) ** 2

    def expose(raw):
        return (
            np.rint((1 - 0.42 * level) * raw + level * lamp).clip(0, 255).astype("u1")
        )

    return replace(pair, left=expose(pair.left), right=expose(pair.right))


def stamps(frames):
    raw = [v for img in frames if img is not None for v in (img.left, img.right)]
    return dict(
        digest=scene.identify(raw),
        pixels=sum(a.size for a in raw),
        clipped=sum(int((a == 255).sum()) for a in raw),
    )


def track(data, frames, reader, calibration):
    scale, factors, _ = calibration
    stream = online.Tracker(reader, data.start_up, frames[0])
    meter = radius.Stream(scale, factors["recurrent"])
    poses, radii = [], []
    reasons = Counter()
    for i in range(1, scene.COUNT + 1):
        j = (i - 1) * scene.E.BLOCK
        frame = frames[i] if i % 2 == 0 else None
        result, step, extra = stream.update(
            i,
            data.command[j : j + scene.E.BLOCK],
            data.gyro[j : j + scene.E.BLOCK + 1],
            frame,
        )
        reasons[result.reason] += 1
        poses.append(result.pose)
        radii.append(meter.update(result, step, extra))
    return np.stack(poses), np.array(radii), dict(reasons)


def stress(packet, reader, calibration, frozen):
    sensors = packet.sensors
    before = stamps(sensors.frames)
    after = tuple(saturate(f, i) for i, f in enumerate(sensors.frames))
    after_stamp = stamps(after)
    if (
        before["digest"] != packet.row["full"]
        or stamps(sensors.frames) != before
        or before["pixels"] != after_stamp["pixels"]
        or before == after_stamp
    ):
        raise ValueError("glare changed the source or did not apply")
    inputs = sensors.start_up, sensors.command, sensors.gyro, after
    dual, supported = reference.evaluate(*inputs)
    x = capture.E.arrays(capture.E.acquire(*inputs))
    keyframe = frozen.evaluate({k: v[None] for k, v in x.items()})[0][0]
    poses, radii, reasons = track(sensors, after, reader, calibration)
    return (
        dict(
            index=packet.index,
            motion=packet.row["motion"],
            physics=packet.row["physics"],
            group=packet.row["group"],
            before=before,
            after=after_stamp,
            reasons=reasons,
            reference_support=supported.sum(0).tolist(),
            supported=int(x["valid"].any(-1).sum()),
        ),
        np.stack([dual[1], keyframe, poses]),
        radii,
    )


def summarize(groups, methods, before, after, bounds):
    n = len(before)
    if (
        before.shape != after.shape
        or before.shape != (n, len(methods), radius.STEPS)
        or not np.isfinite([before, after]).all()
        or min(before.min(), after.min()) < 0
    ):
        raise ValueError("incomplete glare errors")
    result = {}
    for name, ids in groups.items():
        old, new = before[ids], after[ids]
        delta = comparison.bootstrap(new[:, :, -1] - old[:, :, -1])
        entries = {}
        for j, method in enumerate(methods):
            side = {}
            for condition, err in (("normal", old), ("glare", new)):
                end = err[:, j, -1]
                side[condition] = dict(
                    mean_m=float(end.mean()),
                    p95_m=float(np.quantile(end, 0.95)),
                    max_m=float(end.max()),
                    path_m=float(err[:, j].mean()),
                    over80=int((end > 0.08).sum()),
                    over200=int((end > 0.20).sum()),
                )
            entries[method] = dict(change_m=delta[j], **side)
        cover = {}
        for condition, err in (("normal", old), ("glare", new)):
            r = bounds[condition][ids]
            e = err[:, -1]
            if r.shape != e.shape or not np.isfinite(r).all() or r.min() <= 0:
                raise ValueError("bad stress uncertainty")
            cover[condition] = dict(
                simultaneous=int((e <= r).all(-1).sum()),
                narrow=int((r <= 0.08).sum()),
                narrow_miss=int(((r <= 0.08) & (e > 0.08)).sum()),
            )
        result[name] = dict(n=len(ids), methods=entries, radius=cover)
    return result


def run(source, models, scales, scores, out, verify=False, progress=None):
    opencv.serial()
    cv2.setRNGSeed(30)
    (name, readers, selection), calibration, seen = uncertainty.read(
        source, models, scales
    )
    report, doc, index, arrays = evaluate.read(scores, source.pilot, name, selection)
    if doc["calibration"] != calibration[2] or seen & {r["physics"] for r in index}:
        raise ValueError("different calibration or reused drive")
    methods = ["targeted", "keyframe", name]
    rows, positions, radii = [], [], []
    earlier = profile.load().reader
    for packet in matched.regenerate(source, doc, index, glare=True):
        row, pose, bound = stress(packet, readers[name], calibration, earlier)
        rows.append(row)
        positions.append(pose)
        radii.append(bound)
        if progress and len(rows) % 16 == 0:
            progress(len(rows))
    if len({r["physics"] for r in rows}) != len(rows):
        raise ValueError("duplicate glare drive")
    indices = np.array([r["index"] for r in rows])
    groups = {
        k: [i for i, r in enumerate(rows) if r["group"] == k] for k in dataset.TEST
    }
    if tuple(map(len, groups.values())) != (
        (6, 6, 6) if source.pilot else (96, 96, 192)
    ):
        raise ValueError("different glare sample")
    with arrays:
        truth = arrays["truth"][indices, None, :, :2]
        normal = np.stack([arrays["pose_" + k][indices] for k in methods], axis=1)
        bounds = {
            "normal": arrays["radius_recurrent"][indices],
            "glare": np.stack(radii),
        }
    after = np.stack(positions)
    errors = [radius.norm(z[..., :2] - truth) for z in (normal, after)]
    buf = io.BytesIO()
    np.savez_compressed(buf, indices=indices, positions=after, radii=bounds["glare"])
    result = dict(
        format="precision-glare-1",
        scope="synthetic",
        pilot=source.pilot,
        methods=methods,
        score=report,
        selection=selection,
        calibration=calibration[2],
        code=dataset.code(
            matched, matched.previous, evaluate, online, observed, reference
        ),
        driver=digest(Path(__file__).read_bytes()),
        rows=rows,
        predictions=cohort.save(out / "glare.npz", buf.getvalue(), verify),
        summaries=summarize(groups, methods, *errors, bounds),
        parallel=opencv.verify(),
    )
    return cohort.store(out / "glare.json", result, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    capture.arguments(p)
    for key in ("models", "scales", "scores", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    print(
        run(
            dataset.Source(capture.paths(a), a.pilot),
            a.models,
            a.scales,
            a.scores,
            a.out,
            a.verify,
            lambda n: print(n, flush=True),
        )
    )


if __name__ == "__main__":
    main()
