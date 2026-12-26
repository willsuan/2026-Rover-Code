"""Replay a settled and displaced load, a misleading view and a stopped transfer."""

from __future__ import annotations
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np

from active_grasp import demo
from grip_depth.contact import DESTINATION
from rover_replay.records import canonical, digest

from . import calibrate as C, reader as R, score as S, trial as T


def capture(folder, name, eyes, z, times, slides, verify):
    """Preserve the exact detector input. No pose or success labels go here."""
    pixel = z.astype("<f4", copy=False).tobytes()
    sha = R.save(folder / "depth.f32", pixel, verify)
    spec = dict(
        format=R.FORMAT,
        source="synthetic",
        run_id=name,
        epoch=1,
        now_ms=times[-1],
        transform=R.pair_review.AXES,
        channel=R.CHANNEL,
        cameras=eyes,
        frames=[
            [
                dict(
                    sensor_id=eye["sensor_id"],
                    calibration_id=eye["calibration_id"],
                    seq=j,
                    epoch=1,
                    ms=t,
                    error_ms=0,
                )
                for j, t in enumerate(times)
            ]
            for eye in eyes
        ],
        jaw=slides,
        sha256=sha,
    )
    R.timing(spec)
    return R.save(folder / "capture.json", canonical(spec) + b"\n", verify)


def preview(folder, eyes, z, verify):
    """Axial depth previews in 0.1 mm steps and top-down receiver evidence."""
    images = {}

    def add(name, pixels):
        ok, blob = cv.imencode(".png", pixels)
        if not ok:
            raise ValueError("failed camera preview")
        images[name] = R.save(folder / name, blob.tobytes(), verify)

    for i, frames in enumerate(z):
        valid = np.isfinite(frames).sum(0) >= 2
        image = np.zeros((160, 160), np.uint16)
        image[valid] = np.rint(np.nanmedian(frames[:, valid], axis=0) * 10000).astype(
            np.uint16
        )
        add(f"depth-{i}.png", image)
    for key, grid in zip(
        ("first", "second", "combined"), T.pose.maps(eyes, z), strict=True
    ):
        # Gray 128 is no evidence. White is foreground. Black is measured table.
        add(
            key + ".png",
            np.rint(127.5 * (1 + grid.signal)).clip(0, 255).astype(np.uint8),
        )
    return images


def options(rows, limits):
    """Selections are illustration only. The report always retains every start."""
    kinds = ("displaced", "misleading", "stuck", "ambiguous", "slip_stop")
    candidates = {k: [] for k in kinds}
    for row in rows:
        records = row["measurements"]
        base = records["settled"]
        if not base or not base["view"]:
            continue
        primary = S.PRIMARY
        ok = S.outcome(row, "settled", limits)[primary] == "confirmed"
        truth = base["truth"]["hit"]
        pulse = records["pulse"]
        if (
            truth
            and ok
            and pulse["truth"]["settled"]
            and not pulse["truth"]["hit"]
            and pulse["jaw"]
            and S.outcome(row, "pulse", limits)[primary] == "outside"
        ):
            weight = pulse["truth"]["distance_mm"] - base["truth"]["distance_mm"]
            candidates["displaced"].append((weight, row))
        shifted = records["both_shift"]
        changed = S.outcome(row, "both_shift", limits)[primary]
        if shifted["view"] and shifted["view"]["status"] == "available":
            incorrect = changed == ("outside" if truth else "confirmed")
            if incorrect:
                weight = (int(not truth), int(truth == ok), C.error(shifted, "paired"))
                candidates["misleading"].append((weight, row))
        if S.outcome(row, "settled", limits)[primary] == "ambiguous":
            candidates["ambiguous"].append((int(truth), row))
        for key, label in (("stuck", "stuck"), ("slip", "slip_stop")):
            m = records.get(key)
            if m and m["applied"] and not m["verified"] and m["view"]:
                sole = S.outcome(row, key, limits)["optical_interval"] == "confirmed"
                candidates[label].append(((int(sole), int(truth and ok)), row))
    return [
        (label, max(v, key=lambda x: x[0])[1]) for label, v in candidates.items() if v
    ]


def view(folder, name, key, payload, measured, answers, goal, limits, verify):
    _, obs, eyes, z = payload
    stream = name + "-" + key
    files = {}
    radius = None
    if z is not None:
        out = folder / stream
        sha = capture(
            out, stream, eyes, z, obs.timestamps(), measured["slides"], verify
        )
        review = R.review(out, goal, uncalibrated=True)
        seen = review["view"]
        if (
            review["capture"] != sha
            or review["closed_then_open"] != measured["jaw"]
            or seen["estimates"]["paired"] != measured["view"]["estimates"]["paired"]
            or seen["status"] != measured["view"]["status"]
            or digest(z.astype("<f4", copy=False).tobytes()) != measured["depth"]
        ):
            raise ValueError("replayed a different camera record")
        radius = C.radius(seen, limits)
        files = dict(
            capture_folder=stream,
            capture_sha256=sha,
            previews=preview(out, eyes, z, verify),
        )
    return dict(
        record=measured,
        answers=answers,
        radius_mm=radius,
        followup=list(obs.followup) if key not in T.ALTERED else None,
        **files,
    )


def example(folder, label, expected, b, pilot, limits, verify):
    index = expected["index"]
    part = "matched"
    name = f"optical-{part}-{index}-{label}"
    row, (item, choice, views, payload) = T.evaluate(
        part, index, b, pilot, collect=True
    )
    T.vector(row, part, pilot)
    if canonical(row) != canonical(expected):
        raise ValueError("changed source measurement")
    selected = dict(
        displaced=("settled", "pulse"),
        misleading=("settled", "one_shift", "both_shift"),
        ambiguous=("settled",),
        stuck=("settled", "stuck"),
        slip_stop=("settled", "slip"),
    )[label]
    goal = row["plan"]["marker_mm"]
    traces = {}
    captures = {}
    for key in selected:
        current = row["measurements"][key]
        if key == "settled" or key in T.STOPPED:
            with T.I.intervention(key if key in T.STOPPED else "nominal"):
                trace, impact = demo.replay(item, choice.release, current["transfer"])
            traces[key] = dict(trace=trace, impact=impact, transfer=current["transfer"])
        answers = S.outcome(row, key, limits)
        captures[key] = view(
            folder, name, key, payload[key], current, answers, goal, limits, verify
        )
    marker = (np.array(DESTINATION) + np.r_[goal, 0] * 0.001).tolist()
    doc = dict(
        format="receiving-camera-example-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        id=name,
        kind=label,
        part=part,
        index=index,
        scene=row["scene"],
        plan=row["plan"],
        marker_m=marker,
        radius_m=0.005,
        marker_world_mm=goal,
        limits=limits,
        traces=traces,
        observations=captures,
        true_cameras=views[0]["cameras"],
        pulse_start_ms=T.I.PUSH_START,
        pulse_duration_ms=T.I.PUSH_LENGTH,
        **demo.frame(item),
    )
    file = name + ".json"
    return dict(
        id=name,
        kind=label,
        file=file,
        sha256=R.save(folder / file, canonical(doc) + b"\n", verify),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    cv.setNumThreads(1)
    b = T.E.Readers.load()
    limits = C.profile(a.root, b, a.pilot)
    if (a.root / "limits.json").read_bytes() != canonical(limits) + b"\n":
        raise ValueError("changed optical limits")
    rows, manifest = T.load(a.root, "matched", b, a.pilot)
    entries = [
        example(a.output, label, row, b, a.pilot, limits, a.verify)
        for label, row in options(rows, limits)
    ]
    data = dict(
        format="receiving-camera-examples-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        matched=manifest,
        episodes=entries,
    )
    print(
        R.save(a.output / "index.json", canonical(data) + b"\n", a.verify),
        [v["id"] for v in entries],
    )


if __name__ == "__main__":
    main()
