"""Review a synchronized receiving-camera burst offline, with optional slide data."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from grip_depth import pair_review
from rover_replay.records import canonical, digest, identifier, natural, parse, seal

from . import calibrate, detector as D

FORMAT = "receiving-depth-pair-v1"
CHANNEL = "axial_depth_f32le_m"
SHAPE = (2, 5, 160, 160)
SIZE = 4 * int(np.prod(SHAPE))
PROFILE = "a7b6dbd84e039a458a9974efebd87e0b51b2dad8183319387bc0d0172ac78831"


def issued():
    raw = Path(__file__).with_name("limits.json").read_bytes()
    limits = parse(raw)
    if digest(raw) != PROFILE or limits["pilot"] or limits["source"] != "synthetic":
        raise ValueError("expected the fitted synthetic optical radius")
    return limits


def timing(spec):
    fields = pair_review.fields
    fields(
        spec,
        "format source run_id epoch now_ms transform channel cameras frames jaw sha256",
    )
    identifier(spec["run_id"])
    epoch = natural(spec["epoch"], 1)
    now = natural(spec["now_ms"])
    if (
        spec["source"] not in ("synthetic", "recorded")
        or spec["format"] != FORMAT
        or spec["channel"] != CHANNEL
        or spec["transform"] != pair_review.AXES
        or any(
            type(spec[k]) is not list or len(spec[k]) != 2
            for k in ("cameras", "frames")
        )
    ):
        raise ValueError("incorrect receiving record")
    windows = []
    for camera, frames in zip(spec["cameras"], spec["frames"], strict=True):
        sensor, key, *_ = pair_review.geometry(camera)
        if type(frames) is not list or len(frames) != 5:
            raise ValueError("expected five distinct depth stamps")
        times = []
        for frame in frames:
            fields(frame, "sensor_id calibration_id epoch seq ms error_ms")
            t = natural(frame["ms"])
            e = natural(frame["error_ms"], 0, 2)
            seq = natural(frame["seq"])
            if (
                frame["sensor_id"] != sensor
                or frame["calibration_id"] != key
                or natural(frame["epoch"], 1) != epoch
                or t > now
                or times
                and (seq != times[-1][2] + 1 or not 8 <= t - times[-1][0] <= 40)
            ):
                raise ValueError("invalid receiving timestamp")
            times.append((t, e, seq))
        if now - times[-1][0] + times[-1][1] > 80:
            raise ValueError("stale receiving depth")
        windows.append(times)
    for (u, e, _), (v, f, _) in zip(*windows, strict=True):
        if abs(u - v) + e + f > 8:
            raise ValueError("unsynchronized receiving cameras")
    jaw = spec["jaw"]
    if jaw is not None:
        fields(jaw, "closed slides_m")
        D.jaws(**jaw)


def load(folder):
    path = folder / "capture.json"
    if path.stat().st_size > 100000:
        raise ValueError("excessive metadata")
    raw = path.read_bytes()
    spec = parse(raw)
    timing(spec)
    path = folder / "depth.f32"
    if path.stat().st_size != SIZE:
        raise ValueError("incomplete depth window")
    pixels = path.read_bytes()
    if len(pixels) != SIZE or digest(pixels) != spec["sha256"]:
        raise ValueError("changed receiving depth")
    depth = (
        np.frombuffer(pixels, dtype="<f4").reshape(SHAPE).astype(np.float32, copy=False)
    )
    return digest(raw), spec, depth


def diagnose(point, view, jaw, profile):
    point = D.marker(point)
    estimate = view["estimates"]["paired"]
    radius = calibrate.radius(view, profile)
    measured = D.distance(estimate, point) if estimate is not None else None
    return dict(
        marker_mm=point.tolist(),
        distance_mm=measured,
        radius_mm=radius,
        optical_point=D.classify(estimate, point, 0.0),
        optical_interval=D.classify(estimate, point, radius),
        closed_then_open=jaw,
        view=view,
    )


def review(folder, goal, *, uncalibrated=False):
    receipt, spec, depth = load(folder)
    profile = issued() if spec["source"] == "synthetic" and not uncalibrated else None
    view = D.measure(spec["cameras"], depth)
    jaw = D.jaws(**spec["jaw"]) if spec["jaw"] is not None else None
    return dict(
        format="receiving-camera-review-v1",
        scope="offline-diagnostic",
        approval=False,
        source=spec["source"],
        capture=receipt,
        profile=PROFILE if profile else None,
        **diagnose(goal, view, jaw, profile),
    )


def save(path, blob, verify):
    if verify:
        if path.read_bytes() != blob:
            raise ValueError("changed camera replay " + path.name)
    else:
        seal(path, blob)
    return digest(blob)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--marker-mm", type=float, nargs=2, required=True, metavar=("X", "Y")
    )
    p.add_argument("--uncalibrated", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    rec = review(a.capture, a.marker_mm, uncalibrated=a.uncalibrated)
    print(
        rec["view"]["status"],
        rec["optical_interval"],
        save(a.output, canonical(rec) + b"\n", a.verify),
    )


if __name__ == "__main__":
    main()
