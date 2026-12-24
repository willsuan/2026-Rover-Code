"""Offline review of past motion and forecasts of issued requests on stereo logs."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

from ground_motion import observer, native
from progress_response import replay, profile
from rover_replay.records import canonical, digest, parse
from visual_motion import imu, optical
from wheel_localization.signals import DT

import forecast_review as forecast
import rate_review as drive
import visual_review as V


def issued(rec):
    u = rec.requests()
    n = len(rec.body["pairs"]) - 1
    if n < 40 or u.shape != (n * V.R.BLOCK, 2):
        raise ValueError("at least forty complete 100 ms intervals required")
    x = u.reshape(n, V.R.BLOCK, 2)
    if not (x == x[:, :1]).all() or not np.isfinite(x).all() or np.max(abs(x)) > 1.2:
        raise ValueError("need held requests in the forecast range")
    return x[:, 0]


def acquire(rec, accelerated):
    """One chronological pass over both cameras and a shared gyro integration."""
    u = issued(rec)
    if not V.compatible(rec.mount, V.P.load()[1]):
        raise ValueError("requires exact nominal optics and mount")
    frames = rec.frames()
    first = next(frames)
    angle = imu.Attitude(rec.up)
    stereo = optical.Observer(rec.mount)
    stereo.start(first)
    floor = observer.Observer(rec.mount, None if first is None else first.left)
    if accelerated:
        floor.geometry = native.Native(rec.mount)
    raw = dict(raw=[], images=[], quality=[], ground=[])
    index = []
    for j, frame in enumerate(frames, 1):
        start = (j - 1) * V.R.BLOCK
        delta = angle.advance(rec.gyro[start : start + V.R.BLOCK + 1])
        pair = stereo.observe(j, frame, delta)
        field, reason = floor.update(j, None if frame is None else frame.left, delta)
        turn = delta.angle / DT
        raw["raw"].append((*u[j - 1], turn))
        raw["images"].append(pair.solutions)
        raw["quality"].append(pair.quality)
        raw["ground"].append(field)
        index.append(
            dict(
                taken_ms=rec.rows[V.R.ZERO + j * V.R.BLOCK].taken.ms,
                ground_reason=reason,
                stereo_reasons=pair.refusals,
                frame=rec.body["pairs"][j],
                turn_difference_radps=turn
                - rec.rate_report["blocks"][j - 1]["heading_radps"],
            )
        )
    if len(index) != len(u):
        raise ValueError("incomplete video")
    return {k: np.asarray(v, "f4")[None] for k, v in raw.items()}, index


def radii(origin, complete, rows, windows, readers):
    """Show the study's scales only under the simulated timing convention."""
    if origin != "synthetic" or len(rows) != 50 or not complete:
        return None
    steps = np.arange(1, 21) * DT
    return dict(
        scope="synthetic-comparison",
        endpoint_m=readers.observer_factor * DT * sum(x["scale_mps"] for x in rows),
        estimated_m={
            k: (
                f["estimated"] * np.asarray([q["scale_m"][k] for q in windows])
            ).tolist()
            for k, f in readers.factors.items()
        },
        fixed_m={k: (f["fixed"] * steps).tolist() for k, f in readers.factors.items()},
    )


def review(root, *, accelerated=False):
    rec = V.open_recording(root)
    raw, index = acquire(rec, accelerated)
    readers = profile.load()
    rows, windows = replay.evaluate(raw, readers)
    for r, d in zip(rows, index, strict=True):
        r.update(d)
    for q in windows:
        q["taken_ms"] = rows[q["completed"] - 1]["taken_ms"]
    lost = [i for i, pair in enumerate(rec.body["pairs"]) if pair is None]
    return dict(
        format="low-progress-review-1",
        scope="passive-diagnostic",
        approval=False,
        origin=rec.origin,
        launch=asdict(rec.launch),
        key=rec.launch.key,
        recorded_layout=rec.launch.layout,
        observer_layout="none",
        camera=rec.spec["serial"],
        camera_sha256=rec.body["camera_sha256"],
        imu=rec.body["source"],
        input_sha256=digest(rec.blob),
        rates_sha256=digest(rec.rates),
        profile=profile.PROFILE,
        prior=profile.prior.PROFILE,
        source=digest(Path(__file__).read_bytes()),
        reader=digest(Path(replay.__file__).read_bytes()),
        accelerated=accelerated,
        first_direction_conflict_ms=rec.rate_report["first_direction_conflict_ms"],
        units="m-m-rad",
        block_ms=100,
        history=20,
        intervals=len(rows),
        missing=sum(r["fallback"] for r in rows),
        lost_frames=lost,
        blocks=rows,
        windows=windows,
        forecast_frame="instantaneous-forward-left",
        scale_scope="synthetic-model-output",
        diagnostic_radii=radii(rec.origin, not lost, rows, windows, readers),
    )


def errors(poses, windows):
    if not windows:
        raise ValueError("no forecasts")
    actual = np.asarray(
        [
            [
                forecast.relative(poses, w["completed"] - 1, w["completed"] + t)
                for t in range(20)
            ]
            for w in windows
        ]
    )
    result = {}
    for kind in replay.FORECASTS:
        predictions = np.asarray([w["as_issued"][kind] for w in windows])
        e = predictions - actual
        distances = np.linalg.norm(e[..., :2], axis=-1)
        turns = np.abs(np.arctan2(np.sin(e[..., 2]), np.cos(e[..., 2])))
        result[kind] = {
            str(t): dict(
                mean_m=float(distances[:, t - 1].mean()),
                maximum_m=float(distances[:, t - 1].max()),
                mean_rad=float(turns[:, t - 1].mean()),
                worst_origin=int(windows[np.argmax(distances[:, t - 1])]["completed"]),
            )
            for t in (1, 5, 10, 20)
        }
    return result


def score(root, path, reference, *, accelerated=False):
    doc = review(root, accelerated=accelerated)
    raw = canonical(doc) + b"\n"
    if path.stat().st_size != len(raw) or path.read_bytes() != raw:
        raise ValueError("different prediction")
    ref = drive.read(reference)
    result = V.compare(doc, raw, ref, "low-progress-score-1")
    poses = np.array(
        [[x["x_m"], x["y_m"], x["yaw_rad"]] for x in parse(ref)["readings"]]
    )
    result.update(
        scope="passive-diagnostic",
        approval=False,
        overlapping_windows=len(doc["windows"]),
        forecasts=errors(poses, doc["windows"]),
        evaluated="as_issued",
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--accelerated", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if bool(a.reference) != bool(a.score):
        p.error("supply both --reference and --score")
    try:
        doc = (
            score(a.recording, a.out, a.reference, accelerated=a.accelerated)
            if a.reference
            else review(a.recording, accelerated=a.accelerated)
        )
        key = drive.save(a.score or a.out, doc, a.verify)
        print(key, doc["origin"], doc["format"], doc["missing"])
    except (
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        OSError,
        BadZipFile,
        cv2.error,
        RecursionError,
        ImportError,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
