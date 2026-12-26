"""Compare a causal 5 Hz stereo position reader on a completed recording."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

import keyframe_review as earlier
import rate_review as drive
import visual_review as V
from rover_replay.records import canonical, digest
from precision_motion import online, profile, radius


def radii(record, release, stream):
    result, obs, detail = record
    estimate = stream.update(result, obs, detail)
    return dict(
        fixed=release.fixed,
        elapsed=float(
            release.elapsed * release.diagnostic.weights["elapsed"][result.index - 1]
        ),
        recurrent=estimate,
    )


def matches(result, obs, detail):
    constraints = []
    for j, anchor in enumerate(obs.edges.anchor):
        if anchor < 0:
            continue
        valid = bool(obs.edges.valid[j])
        refined = bool(detail.refined[j])
        constraints.append(
            dict(
                kind=("previous", "long")[j],
                anchor=int(anchor),
                separation_ms=100 * (result.index - int(anchor)),
                valid=valid,
                strong=bool(obs.edges.strong[j]),
                broad_m=obs.edges.delta[j].tolist() if valid else None,
                direct_m=detail.fine[j].tolist() if refined else None,
                broad_weight=float(result.weights[j + 1]),
                direct_weight=float(result.weights[j + 3]),
            )
        )
    return constraints


def review(root, *, with_dual=False, native=False):
    rec = V.open_recording(root)
    if not V.compatible(rec.mount, V.P.load()[1]):
        raise ValueError("precision review requires the measured nominal rig")
    release = profile.load()
    slots = rec.body["pairs"]
    requests = rec.requests()
    exposures = {x["sample"]: x for x in rec.spec["observations"]}

    def bound(k):
        row = slots[k]
        if row is None:
            return None
        receipt = exposures[row["sample"]]
        return dict(
            row,
            **{
                key: receipt[key]
                for key in ("left_ns", "right_ns", "ready_ns", "clock_bound_ns")
            },
        )

    frames = rec.frames()
    first = next(frames)
    reader = online.Tracker(release.reader, rec.up, first, fast=native)
    base = (
        earlier.dual.Stream(
            earlier.previous.load().observer, rec.up, *earlier.pair(first)
        )
        if with_dual
        else None
    )
    # This scale was calibrated for 50 synthetic observations together. It
    # cannot assign a coverage statement to an arbitrary route or vehicle.
    show_radius = rec.origin == "synthetic" and len(slots) == radius.STEPS + 1
    monitor = (
        radius.Stream(release.diagnostic, release.recurrent) if show_radius else None
    )
    last_pair = 0 if first is not None else None
    last_match = None
    blocks = []
    unsupported = []
    for i, frame in enumerate(frames, 1):
        start = (i - 1) * V.R.BLOCK
        end = start + V.R.BLOCK
        u, rates = requests[start:end], rec.gyro[start : end + 1]
        scheduled = i % 2 == 0
        row = reader.update(i, u, rates, frame if scheduled else None)
        result, obs, detail = row
        methods = {
            "prior": dict(pose=earlier.point(result.prior)),
            "precision": dict(pose=earlier.point(result.pose)),
        }
        if base is not None:
            other = base.update(i, u, rates, *earlier.pair(frame))
            methods["targeted"] = dict(
                pose=asdict(other.pose), available=list(other.available)
            )
        if obs.delivered:
            last_pair = i
        if obs.edges.valid.any():
            last_match = i
        elif scheduled:
            unsupported.append(i)
        blocks.append(
            dict(
                index=i,
                taken_ms=rec.rows[V.R.ZERO + end].taken.ms,
                frame=bound(i),
                scheduled=scheduled,
                delivered=bool(obs.delivered),
                reason=result.reason,
                pair_age_ms=None if last_pair is None else 100 * (i - last_pair),
                match_age_ms=None if last_match is None else 100 * (i - last_match),
                prior_weight=float(result.weights[0]),
                matches=matches(result, obs, detail),
                residual_m=result.residual.tolist(),
                prediction_m=result.prediction.tolist(),
                position_offset_m=(result.pose[:2] - result.prior[:2]).tolist(),
                observer=methods,
                simulated_radius_m=radii(row, release, monitor)
                if show_radius
                else None,
            )
        )
    if not blocks or len(blocks) != len(slots) - 1:
        raise ValueError("incomplete precision drive")
    lost = [i for i, v in enumerate(slots) if v is None]
    return dict(
        format="precision-review-1",
        scope="passive-diagnostic",
        approval=False,
        origin=rec.origin,
        launch=asdict(rec.launch),
        key=rec.launch.key,
        observed_wheels=rec.launch.layout,
        estimator_wheels="none",
        camera=rec.spec["serial"],
        imu=rec.body["source"],
        input_sha256=digest(rec.blob),
        rates_sha256=digest(rec.rates),
        camera_sha256=rec.body["camera_sha256"],
        camera_profile=V.P.PROFILE,
        estimator=profile.POSE,
        selection=profile.SELECTION,
        earlier_reader=earlier.profile.PROFILE,
        backend="native" if native else "reference",
        targeted=earlier.previous.PROFILE if with_dual else None,
        diagnostic=dict(
            scale=profile.SCALE,
            calibration=profile.CALIBRATION,
            scope="synthetic-five-second-comparison",
        )
        if show_radius
        else None,
        gyro_bias_radps=rec.bias.tolist(),
        first_direction_conflict_ms=rec.rate_report["first_direction_conflict_ms"],
        intervals=len(blocks),
        initial=bound(0),
        lost=lost,
        lost_scheduled=[i for i in lost if i % 2 == 0],
        unsupported=unsupported,
        missing=len(unsupported),
        blocks=blocks,
    )


def score(root, raw, reference, *, with_dual=False, native=False):
    actual = review(root, with_dual=with_dual, native=native)
    if canonical(actual) + b"\n" != raw:
        raise ValueError("changed precision review or settings")
    ref = drive.read(reference)
    checked = V.compare(actual, raw, ref, "precision-score-1")
    checked.update(scope=actual["scope"], approval=False, radius_check=None)
    if actual["diagnostic"] is not None:
        truth = V.reference_for(actual, ref)
        path = [row["observer"]["precision"]["pose"] for row in actual["blocks"]]
        error = radius.norm(np.array([[p["x"], p["y"]] for p in path]) - truth[:, :2])
        results = {}
        for k in radius.METHODS:
            limits = np.array(
                [row["simulated_radius_m"][k] for row in actual["blocks"]]
            )
            misses = np.flatnonzero(error > limits)
            results[k] = dict(
                covered=not len(misses),
                first_miss=int(misses[0]) + 1 if len(misses) else None,
                missed_steps=len(misses),
                mean_m=float(limits.mean()),
                peak_excess_m=float(np.maximum(0, error - limits).max()),
            )
        checked["radius_check"] = results
    return checked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("review", type=Path)
    p.add_argument(
        "--with-dual",
        action="store_true",
        help="also run the earlier targeted 10 Hz reader",
    )
    p.add_argument(
        "--native",
        action="store_true",
        help="use the compiled ground registration backend",
    )
    p.add_argument("--reference", type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if bool(a.reference) != bool(a.score):
        p.error("supply both --reference and --score")
    options = dict(with_dual=a.with_dual, native=a.native)
    try:
        if a.reference:
            doc = score(a.recording, drive.read(a.review), a.reference, **options)
        else:
            doc = review(a.recording, **options)
        print(
            drive.save(a.score or a.review, doc, a.verify),
            doc["origin"],
            doc["intervals"],
            doc["missing"],
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        OSError,
        RecursionError,
        BadZipFile,
        ImportError,
        cv2.error,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
