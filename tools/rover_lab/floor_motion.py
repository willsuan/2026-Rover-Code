"""Offline comparison of the two ground observers on a joined stereo recording."""

from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import argparse
from zipfile import BadZipFile

import cv2
import numpy as np
from rover_replay import rate_stream as R
from rover_replay.records import digest, canonical
from visual_motion import profile as stereo
from wheel_localization import signals
from ground_motion import profile, online, native

import visual_review as visual


def images(frame, mode):
    if frame is None:
        return None, None
    return frame.left, frame.right if mode == "dual" else None


def estimate(step):
    return dict(
        pose=asdict(step.pose),
        velocity=step.velocity,
        available=step.available,
        weights=step.weights,
        estimated_error_mps=step.estimated_error_mps,
    )


def replay(rec, suite, geometry):
    frames = rec.frames()
    first = next(frames)
    readers = {
        mode: online.Stream(model, rec.up, *images(first, mode), geometry=geometry)
        for mode, model in suite.models.items()
    }
    u = rec.requests()
    tracks = {m: [] for m in readers}
    blocks = []
    for i, image in enumerate(frames, 1):
        j = (i - 1) * R.BLOCK
        controls = u[j : j + R.BLOCK]
        gyro = rec.gyro[j : j + R.BLOCK + 1]
        for mode, r in readers.items():
            tracks[mode].append(r.update(i, controls, gyro, *images(image, mode)))
        a, b = tracks["mono"][-1], tracks["dual"][-1]
        if (
            a.heading_radps != b.heading_radps
            or a.local != b.local
            or a.ground_reason != b.ground_reason
            or not np.array_equal(a.ground, b.ground)
            or a.available[0] != b.available[0]
        ):
            raise ValueError("the two left streams disagree")
        blocks.append(
            dict(
                index=i,
                taken_ms=rec.rows[R.ZERO + i * R.BLOCK].taken.ms,
                frame=rec.body["pairs"][i],
                observer={m: estimate(t[-1]) for m, t in tracks.items()},
                ground=a.ground.tolist(),
                heading_radps=a.heading_radps,
                turn_difference_radps=a.heading_radps
                - rec.rate_report["blocks"][i - 1]["heading_radps"],
                ground_reason=a.ground_reason,
                stereo_reasons=b.stereo_reasons,
            )
        )
    if len(blocks) != len(rec.body["pairs"]) - 1 or not blocks:
        raise ValueError("incomplete ground evidence")
    return tracks, blocks


def baselines(mono, blocks):
    w = np.array([v.heading_radps for v in mono])[None]
    local = np.array([v.local for v in mono])
    floor = np.stack([x.ground[1:3] if x.available[0] else x.local for x in mono])
    for name, speeds in (("local", local), ("ground", floor)):
        poses = signals.integrate(speeds[None], w)[0]
        for step, (x, y, t), v in zip(blocks, poses, speeds, strict=True):
            step["observer"][name] = dict(
                velocity=v.tolist(), pose=dict(x=float(x), y=float(y), yaw=float(t))
            )


def review(root, *, accelerated=False):
    rec = visual.open_recording(root)
    if not visual.compatible(rec.mount, stereo.load()[1]):
        raise ValueError("motion profile requires exact nominal optics and mount")
    suite = profile.load()
    tracks, blocks = replay(rec, suite, native.Native if accelerated else None)
    baselines(tracks["mono"], blocks)
    missing = {
        key: sum(not any(s.available) for s in values) for key, values in tracks.items()
    }
    return dict(
        format="ground-review-1",
        scope="passive-diagnostic",
        origin=rec.origin,
        launch=asdict(rec.launch),
        key=rec.launch.key,
        recorded_layout=rec.launch.layout,
        observer_layout="none",
        input_sha256=digest(rec.blob),
        rates_sha256=digest(rec.rates),
        camera_sha256=rec.body["camera_sha256"],
        camera=rec.spec["serial"],
        imu=rec.body["source"],
        gyro_bias_radps=rec.bias.tolist(),
        first_direction_conflict_ms=rec.rate_report["first_direction_conflict_ms"],
        profile=profile.PROFILE,
        comparison_winner_on_development=suite.chosen,
        assumption="nominal-horizontal",
        missing=missing[suite.chosen],
        missing_by_mode=missing,
        uncertainty={
            k: profile.uncertainty(suite.limits[k], v) for k, v in tracks.items()
        },
        intervals=len(blocks),
        blocks=blocks,
        hardware_authorized=False,
    )


def score(root, raw, reference, *, accelerated=False):
    result = review(root, accelerated=accelerated)
    if canonical(result) + b"\n" != raw:
        raise ValueError("different ground replay")
    report = visual.compare(result, raw, reference, "ground-score-1")
    for k, interval in result["uncertainty"].items():
        if interval is None:
            continue
        method = report["methods"][k]
        method["covered"] = {
            name: None if interval[name] is None else method["end_m"] <= interval[name]
            for name in ("fixed_m", "pooled_m", "conditional_m")
        }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--native", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if bool(a.reference) != bool(a.score):
        p.error("an independent reference and score path must accompany one another")
    try:
        if a.reference:
            doc = score(
                a.recording,
                visual.drive.read(a.report),
                visual.drive.read(a.reference),
                accelerated=a.native,
            )
            out = a.score
        else:
            doc = review(a.recording, accelerated=a.native)
            out = a.report
        key = visual.drive.save(out, doc, a.verify)
        print(key, doc["origin"], doc["intervals"], doc["missing"])
    except (
        ValueError,
        TypeError,
        KeyError,
        ImportError,
        OverflowError,
        OSError,
        RecursionError,
        BadZipFile,
        cv2.error,
        np.linalg.LinAlgError,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
