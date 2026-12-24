"""Compare a recorded stationary stereo observation and an optional separate mount survey."""

from __future__ import annotations
from dataclasses import asdict
import argparse
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

import visual_review as visual
from ground_motion import rig_check, consensus, rig_profile, visibility
from rover_replay import mount, rate_stream
from rover_replay.records import digest, identifier
from visual_motion import imu, profile


def consistency(first, up):
    reference = rig_profile.load()
    details = {}
    for name in ("sgbm", "tiled", "vote"):
        measured = (
            consensus.vote(first, up)
            if name == "vote"
            else rig_check.observe(first, up, name)
        )
        details[name] = asdict(measured)
        if name == "vote":
            score = reference.metric.score(measured)
    tests = {}
    for name, limit in reference.cuts.items():
        value = score if name == "whitened" else details[name]["score_px"]
        tests[name] = dict(
            value=value,
            limit=limit,
            unit="normalized" if name == "whitened" else "px",
            comparison="unknown"
            if value is None
            else "above"
            if value > limit
            else "within",
        )
    return dict(
        scope="synthetic-reference-only",
        profile=rig_profile.PROFILE,
        measurements=details,
        tests=tests,
    )


def fit(matrix):
    return mount.PoseFit(matrix[:3, :3], matrix[:3, 3])


def disagreement(reported, measured, camera):
    """Change in inferred point coordinates from substituting the measured pose."""
    c = np.array(
        [
            [camera.cx_px, camera.cy_px],
            [0.0, 0.0],
            [0.0, camera.height - 1],
            [camera.width - 1.0, 0.0],
            [camera.width - 1.0, camera.height - 1.0],
        ]
    )
    rays = np.column_stack(
        ((c - [camera.cx_px, camera.cy_px]) / camera.f_px, np.ones(len(c)))
    )
    delta = reported.delta(measured)
    examples = []
    for z in (1.0, 3.0):
        points = z * rays
        d = points @ (measured.rotation - reported.rotation).T + delta[:3]
        lengths = np.linalg.norm(d, axis=1)
        examples.append(
            dict(
                axial_m=z,
                center_m=float(lengths[0]),
                max_corner_m=float(lengths[1:].max()),
            )
        )
    return dict(
        translation_m=delta[:3].tolist(),
        rotation_vector_rad=delta[3:].tolist(),
        distance_m=float(np.linalg.norm(delta[:3])),
        angle_rad=float(np.linalg.norm(delta[3:])),
        examples=examples,
    )


def survey(rec, raw, left_frame):
    info, _, _, _ = mount.load(raw)
    cam = rec.mount.calibration
    expected = dict(
        width=cam.width,
        height=cam.height,
        fx=cam.f_px,
        fy=cam.f_px,
        cx=cam.cx_px,
        cy=cam.cy_px,
    )
    # Only the recorded alias is supplied. The survey reference and optical
    # convention remain fixed regardless of sensor naming.
    frame = info["frame"] if left_frame is None else identifier(left_frame)
    if (
        info["camera"] != expected
        or info["origin"] != rec.origin
        or info["serial"] != rec.spec["serial"]
        or info["calibration"] != rec.spec["calibration"]
        or info["reference"] != "base_link"
        or frame != rec.spec["frame"]
    ):
        raise ValueError("different survey frame, origin or camera")
    acquired = {x["sha256"] for x in rec.body["pairs"] if x}
    if any(k["source_sha256"] in acquired for k in info["groups"]):
        raise ValueError("reused camera acquisition in a separate survey")
    result = mount.solve(raw)
    measured = fit(np.asarray(result["reference_from_optical"]))
    return dict(
        recording_frame=frame,
        survey=result,
        declared_to_survey=disagreement(
            fit(rec.mount.body_from_optical), measured, cam
        ),
    )


def review(root, *, level=False, survey_data=None, left_frame=None):
    if type(level) is not bool or (survey_data is None and left_frame is not None):
        raise ValueError("unexpected surface or missing survey")
    rec = visual.open_recording(root)
    imu.level(rec.up)
    # Only frame zero has a witnessed rest interval. Still check the other
    # opportunities, timing and hashes before accepting the recording.
    stream = rec.frames()
    first = next(stream)
    delivered = int(first is not None) + sum(image is not None for image in stream)
    matched = visual.compatible(rec.mount, profile.load()[1])
    support = None
    if not level:
        reason = "no horizontal surface attestation"
    elif not matched:
        reason = "outside reference profile"
    elif first is None:
        reason = "missing stationary pair"
    else:
        support = visibility.inspect(first)
        reason = "" if support.informative else "insufficient distributed texture"
    return dict(
        format="stationary-review-2",
        surface_support=None if support is None else asdict(support),
        scope="offline-diagnostic",
        origin=rec.origin,
        key=rec.launch.key,
        run=rec.launch.run,
        body_sha256=digest(rec.blob),
        rates_sha256=digest(rec.rates),
        manifest_sha256=rec.body["camera_sha256"],
        camera=rec.spec["serial"],
        calibration=rec.spec["calibration"],
        frame=rec.spec["frame"],
        imu=rec.body["source"],
        imu_calibration=rec.body["calibration"],
        epoch=rec.launch.epoch,
        at_rest_ms=rec.rows[rate_stream.ZERO].taken.ms,
        up_at_rest=rec.up.tolist(),
        stationary_pair=rec.body["pairs"][0],
        opportunities=len(rec.body["pairs"]),
        delivered=delivered,
        profile_match=matched,
        level_surface_declared=level,
        unavailable=reason,
        plane=None if reason else consistency(first, rec.up),
        independent_survey=None
        if survey_data is None
        else survey(rec, survey_data, left_frame),
        hardware_authorized=False,
        calibration_changed=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--level-surface",
        action="store_true",
        help="the stationary view was made on a known horizontal surface",
    )
    p.add_argument("--survey", type=Path)
    p.add_argument("--left-frame", help="recording alias for survey left_optical")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    try:
        doc = review(
            a.recording,
            level=a.level_surface,
            survey_data=None if a.survey is None else visual.drive.read(a.survey),
            left_frame=a.left_frame,
        )
        key = visual.drive.save(a.output, doc, a.verify)
        print(
            key,
            doc["origin"],
            doc["unavailable"]
            or {k: q["comparison"] for k, q in doc["plane"]["tests"].items()},
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        OverflowError,
        RecursionError,
        BadZipFile,
        cv2.error,
        np.linalg.LinAlgError,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
