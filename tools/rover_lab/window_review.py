"""Camera-only stereo odometry. Preserve disconnected segments without inventing poses."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from zipfile import BadZipFile
import argparse

import cv2
import numpy as np

import post_dataset
import rate_review as drive
import stereo_replay as stereo
import visual_review as V
from rover_replay.records import canonical, digest, identifier
from stereo_odometry import motion, descriptors, pipeline, sparse, refine
from stereo_odometry.window import stream, tracker, capture, bundle, landmarks
from stereo_quality import data
from study_io import opencv
from visual_motion import imu


@dataclass(frozen=True)
class Slot:
    image: data.Images | None
    taken_ms: int | None
    exposure_ns: int | None
    bound_ns: int
    frame: dict | None
    reason: str


def synchronized(rec):
    observations = iter(rec.spec["observations"])
    for j, image in enumerate(rec.frames()):
        t = rec.rows[V.R.ZERO + j * V.R.BLOCK].taken.ms
        if image is None:
            yield Slot(None, t, None, 0, None, "missing")
            continue
        row = next(observations)
        yield Slot(
            image, t, row["left_ns"], row["clock_bound_ns"], rec.body["pairs"][j], ""
        )


def standalone(spec, camera, items):
    timeline = stereo.Timeline(spec)
    for row, blob, key in items:
        reason = timeline.check(row)
        image = stereo.decode(blob, camera)
        if (
            not reason
            and row["ready_ns"]
            < max(row["left_ns"], row["right_ns"]) + row["clock_bound_ns"]
        ):
            reason = "uncertain_exposure"
        frame = dict(sample=row["sample"], sha256=key)
        yield Slot(
            None if reason else image,
            None,
            row["left_ns"],
            row["clock_bound_ns"],
            frame,
            reason or "",
        )


def inputs(root, rectified):
    if rectified:
        spec, key, items = post_dataset.dataset(root)
        camera = stereo.header(spec)
        for field in ("run", "serial", "frame", "calibration"):
            identifier(spec[field])
        extra = dict(camera_sha256=key)
        return spec, camera, None, standalone(spec, camera, items), extra
    rec = V.open_recording(root)
    extra = dict(
        camera_sha256=rec.body["camera_sha256"],
        launch=asdict(rec.launch),
        key=rec.launch.key,
        imu=rec.body["source"],
        input_sha256=digest(rec.blob),
        rates_sha256=digest(rec.rates),
        level_from_start=imu.level(rec.up).tolist(),
        body_from_optical=rec.mount.body_from_optical.tolist(),
    )
    return rec.spec, rec.mount.calibration, rec.mount, synchronized(rec), extra


def describe(reading, mount):
    pair, step = reading.pair, reading.step
    support = None
    if pair is not None:
        support = {k: v for k, v in pair.status.items() if k != "transform"}
    if not reading.accepted:
        return dict(support=support, window=None, optical=None, body=None)
    optical = {"original": pair.pose, "rolling": step.rolling}
    body = (
        None
        if mount is None
        else {
            k: stream.optical_to_body(m, mount.body_from_optical).tolist()
            for k, m in optical.items()
        }
    )
    window = dict(
        fallback=step.reason or None,
        poses=step.poses,
        landmarks=step.landmarks,
        long_tracks=step.long_tracks,
        iterations=step.iterations,
        before_px=step.before if not step.reason else None,
        after_px=step.after if not step.reason else None,
    )
    return dict(
        support=support,
        window=window,
        optical={k: x.tolist() for k, x in optical.items()},
        body=body,
    )


def review(root, *, rectified=False, accelerated=False):
    spec, camera, mount, inputs_, info = inputs(root, rectified)
    opencv.serial()
    cv2.setRNGSeed(86)
    options = {}
    if accelerated:
        import _stereo_window as backend
        from stereo_odometry.window import fast, native

        info["backend"] = capture.files(backend, fast, native)
        options = dict(solver=native.solve, matcher=fast.Recovery)
    observer = stream.Reader(
        camera, usable_rows=mount.usable_rows if mount else None, **options
    )
    initial = None
    blocks = []
    connected = []
    for i, item in enumerate(inputs_):
        result = observer.update(
            i, item.exposure_ns, item.image, bound_ns=item.bound_ns, loss=item.reason
        )
        event = dict(
            index=i,
            taken_ms=item.taken_ms,
            left_ns=item.exposure_ns,
            bound_ns=item.bound_ns,
            frame=item.frame,
            reason=result.reason or None,
        )
        if i == 0:
            initial = event
            continue
        if result.accepted:
            if not connected or connected[-1]["last"] != i - 1:
                connected.append(dict(first=i - 1, last=i))
            connected[-1]["last"] = i
        blocks.append(dict(**event, tracks=result.tracks, **describe(result, mount)))
    if not blocks:
        raise ValueError("need two or more stereo opportunities")
    refused = Counter(b["reason"] for b in blocks if b["reason"])
    fallbacks = Counter(
        b["window"]["fallback"]
        for b in blocks
        if b["window"] and b["window"]["fallback"]
    )
    lost = sum(refused.values())
    return dict(
        format="stereo-window-review-2",
        accelerated=accelerated,
        origin=spec["origin"],
        scope="passive-diagnostic",
        approval=False,
        mode="rectified" if rectified else "synchronized",
        camera=spec["serial"],
        camera_frame=spec["frame"],
        calibration=spec["calibration"],
        intrinsics=asdict(camera),
        usable_rows=observer.rows,
        transforms="previous_from_current_m",
        width=stream.WIDTH,
        ratio=stream.RATIO,
        iterations=stream.ITERATIONS,
        code=capture.files(
            stream,
            tracker,
            bundle,
            landmarks,
            capture,
            motion,
            descriptors,
            pipeline,
            sparse,
            refine,
            data,
            stereo,
            V,
            imu,
        ),
        driver=digest(Path(__file__).read_bytes()),
        opencv=opencv.verify(),
        numpy=np.__version__,
        intervals=len(blocks),
        missing=lost,
        accepted=len(blocks) - lost,
        connected=connected,
        refused=dict(refused),
        fallbacks=dict(fallbacks),
        initial=initial,
        blocks=blocks,
        **info,
    )


def prefix(actual, method, truth):
    # The up reading changes only the scoring frame, never the estimator.
    start = np.asarray(actual["level_from_start"])
    transform = np.eye(4)
    errors = []
    angles = []
    for item, ref in zip(actual["blocks"], truth, strict=True):
        if item["body"] is None:
            break
        transform = transform @ item["body"][method]
        pose = start @ transform[:3]
        if pose[2, 2] < 0.55:
            break
        errors.append(float(np.linalg.norm(pose[:2, 3] - ref[:2])))
        delta = imu.yaw(pose) - ref[2]
        angles.append(abs(float(np.arctan2(np.sin(delta), np.cos(delta)))))
    complete = len(errors) == len(truth)
    return dict(
        prefix=len(errors),
        complete=complete,
        mean_prefix_m=float(np.mean(errors)) if errors else None,
        peak_prefix_m=max(errors, default=None),
        end_m=errors[-1] if complete else None,
        heading_rad=angles[-1] if complete else None,
    )


def score(root, report, reference, *, accelerated=False):
    actual = review(root, accelerated=accelerated)
    raw = canonical(actual) + b"\n"
    with report.open("rb") as f:
        if f.read(len(raw) + 1) != raw:
            raise ValueError("changed window review")
    ref = drive.read(reference)
    truth = V.reference_for(actual, ref)
    return dict(
        format="stereo-window-comparison-1",
        scope=actual["scope"],
        origin=actual["origin"],
        key=actual["key"],
        review=digest(raw),
        reference=digest(ref),
        intervals=actual["intervals"],
        missing=actual["missing"],
        methods={k: prefix(actual, k, truth) for k in ("original", "rolling")},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("review", type=Path)
    p.add_argument(
        "--rectified",
        action="store_true",
        help="standalone stereo manifest, no body transform",
    )
    p.add_argument(
        "--accelerated",
        action="store_true",
        help="explicitly require the native optimizer and masked search",
    )
    p.add_argument("--reference", type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if bool(a.reference) != bool(a.score) or (a.rectified and a.score):
        p.error("supply both --reference and --score for synchronized data only")
    try:
        if a.reference:
            value = score(a.recording, a.review, a.reference, accelerated=a.accelerated)
            out = a.score
        else:
            value = review(
                a.recording, rectified=a.rectified, accelerated=a.accelerated
            )
            out = a.review
        print(
            drive.save(out, value, a.verify),
            value["origin"],
            value["intervals"],
            value["missing"],
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        OSError,
        RecursionError,
        ImportError,
        BadZipFile,
        cv2.error,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
