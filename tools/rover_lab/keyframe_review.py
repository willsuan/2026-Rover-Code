"""Inspect lower-rate stereo corrections on a completed, clock-checked recording."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

import rate_review as drive
import visual_review as V
from rover_replay.records import canonical, digest
from keyframe_motion import design, edges, online, profile, quality
from ground_motion import online as dual
from progress_response import profile as previous


def point(a):
    return dict(zip(("x", "y", "yaw"), map(float, a), strict=True))


def pair(frame):
    return (None, None) if frame is None else (frame.left, frame.right)


def diagnose(origin, source, traces, release):
    """Only report simulated error radii at the predeclared endpoint."""
    if origin != "synthetic" or len(source) != quality.STEPS:
        return None
    x = {k: v[None] for k, v in edges.arrays(source).items()}
    z = design.prepare(x, release.reader.recipe)
    positions = np.stack([r.pose for r in traces])[None]
    mass = np.stack([r.mass for r in traces[1::2]])[None]
    evidence = quality.features(x, z, positions, mass)
    radii = release.diagnostic.radius(evidence)
    return dict(
        scope="synthetic-five-second-comparison",
        calibration=release.calibration,
        radius_m={k: float(x[0]) for k, x in radii.items()},
        longest_unsupported_ms=int(
            evidence.data[0, quality.FIELDS.index("longest_gap")]
        )
        * 200,
        flags=dict(
            last_missing=bool(evidence.last_missing[0]),
            scheduled_image_loss=bool((~x["delivered"][0, 1::2]).any()),
            unsupported_one_second=bool(evidence.outage[0]),
            fewer_than_five_matches=bool(evidence.limited[0]),
        ),
    )


def review(root, *, with_dual=False):
    rec = V.open_recording(root)
    if not V.compatible(rec.mount, V.P.load()[1]):
        raise ValueError("keyframe review requires the measured nominal rig")
    release = profile.load()
    requests = rec.requests()
    slots = rec.body["pairs"]
    exposures = {x["sample"]: x for x in rec.spec["observations"]}

    def bound(k):
        p = slots[k]
        if p is None:
            return None
        z = exposures[p["sample"]]
        return dict(
            p,
            **{a: z[a] for a in ("left_ns", "right_ns", "ready_ns", "clock_bound_ns")},
        )

    frames = rec.frames()
    first = next(frames)
    stream = edges.Frontend(rec.up, first, mode=release.reader.recipe.mode)
    fusion = online.Filter(release.reader, first is not None)
    baseline = (
        dual.Stream(previous.load().observer, rec.up, *pair(first))
        if with_dual
        else None
    )
    blocks = []
    inputs = []
    estimates = []
    for i, frame in enumerate(frames, 1):
        start = (i - 1) * V.R.BLOCK
        end = start + V.R.BLOCK
        u = requests[start:end]
        rates = rec.gyro[start : end + 1]
        obs = stream.update(i, u, rates, frame if not i % 2 else None)
        result = fusion.advance(obs)
        inputs.append(obs)
        estimates.append(result)
        methods = {
            k: dict(pose=point(a))
            for k, a in (("prior", result.prior), ("keyframes", result.pose))
        }
        if baseline is not None:
            old = baseline.update(i, u, rates, *pair(frame))
            methods["targeted"] = dict(
                pose=asdict(old.pose), available=list(old.available)
            )
        matches = []
        for j, anchor in enumerate(result.anchor):
            if anchor < 0:
                continue
            matches.append(
                dict(
                    kind=("previous", "long")[j],
                    anchor=int(anchor),
                    valid=bool(result.valid[j]),
                    strong=bool(result.strong[j]),
                    translation_change_m=obs.edges.delta[j].tolist(),
                    weight=float(result.mass[j + 1]),
                )
            )
        blocks.append(
            dict(
                index=i,
                taken_ms=rec.rows[V.R.ZERO + end].taken.ms,
                frame=bound(i),
                scheduled=i % 2 == 0,
                delivered=result.delivered,
                reason=result.reason,
                prior_weight=float(result.mass[0]),
                matches=matches,
                bias_m=result.shift.tolist(),
                position_offset_m=(result.pose[:2] - result.prior[:2]).tolist(),
                observer=methods,
            )
        )
    if len(blocks) != len(slots) - 1 or not blocks:
        raise ValueError("incomplete lower-rate drive")
    absent = [i for i, x in enumerate(slots) if x is None]
    unsupported = [v.index for v in estimates if v.index % 2 == 0 and not v.valid.any()]
    return dict(
        format="keyframe-review-1",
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
        reader=profile.PROFILE,
        selection=release.selection,
        configuration=asdict(release.reader.recipe),
        targeted=previous.PROFILE if with_dual else None,
        gyro_bias_radps=rec.bias.tolist(),
        first_direction_conflict_ms=rec.rate_report["first_direction_conflict_ms"],
        intervals=len(blocks),
        initial=bound(0),
        lost=absent,
        lost_scheduled=[i for i in absent if i % 2 == 0],
        unsupported=unsupported,
        missing=len(unsupported),
        blocks=blocks,
        endpoint=diagnose(rec.origin, inputs, estimates, release),
    )


def score(root, raw, reference, *, with_dual=False):
    report = review(root, with_dual=with_dual)
    if canonical(report) + b"\n" != raw:
        raise ValueError("changed keyframe review")
    return V.compare(report, raw, drive.read(reference), "keyframe-score-1")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("review", type=Path)
    p.add_argument(
        "--with-dual", action="store_true", help="compare the prior 10 Hz observer"
    )
    p.add_argument("--reference", type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if bool(a.reference) != bool(a.score):
        p.error("supply both --reference and --score for the independent comparison")
    try:
        if a.reference:
            doc = score(
                a.recording, drive.read(a.review), a.reference, with_dual=a.with_dual
            )
            path = a.score
        else:
            doc = review(a.recording, with_dual=a.with_dual)
            path = a.review
        print(
            drive.save(path, doc, a.verify),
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
        cv2.error,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
