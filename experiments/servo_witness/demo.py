"""Save aligned images and telemetry for a legitimate correction and an impostor."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv
import numpy as np

from active_grasp import demo as G
from optical_release import reader as R, demo as O
from release_reference import demo as D
from rover_replay.records import canonical

from . import reader as L, trial as T, fixture as F


def select(rows):
    candidates = []
    for row in rows:
        read = row["measurements"][T.RAW]
        if not read or not read["truth"] or not read["truth"]["settled"]:
            continue
        moved = T.verdict(row, "moved", "history")
        base = T.verdict(row, "coupled", "independent")
        guard = T.verdict(row, "coupled", "history")
        common = T.verdict(row, "common", "history")
        if (
            moved["reason"] != "accepted"
            or base["reason"] != "accepted"
            or guard["state"] != "withheld"
            or common["state"] != base["state"]
        ):
            continue
        hit = read["truth"]["hit"]
        wrong = not hit and base["state"] == "confirmed"
        correct = moved["state"] == ("confirmed" if hit else "outside")
        frames = row["observed"]["coupled"]["original"]["frames"]
        d = frames[base["frame"]]["distance_mm"]
        if d is not None:
            margin = (
                min(5 - d, read["truth"]["distance_mm"] - 5)
                if wrong
                else abs(d - read["truth"]["distance_mm"])
            )
            candidates.append(((int(wrong), int(correct), margin), row))
    if not candidates:
        raise ValueError("no resolved comparison in this group")
    return max(candidates, key=lambda x: x[0])[1]


def write(path, row, key, payload, verify):
    _, _, _, obs, cameras, exposures = payload
    exp = exposures[F.view(key)]
    expected = row["observed"][key]
    read = row["measurements"][T.RAW]
    # A single anonymous run ID is reused for every sensor condition.
    run_id = "hold-" + row["receipt"][:20]
    receipt = O.capture(
        path, run_id, cameras, exp.depth, obs.timestamps(), read["slides"], verify
    )
    _, spec, _ = R.load(path)
    _, layout = L.W.identity("relocated")
    metadata = dict(
        format=L.FORMAT,
        source="synthetic",
        run_id=run_id,
        epoch=spec["epoch"],
        capture_sha256=receipt,
        layout_sha256=layout,
        survey_sha256=L.A.B.SURVEY,
        frames=[
            dict(
                sensor_id=c["sensor_id"],
                calibration_id=c["calibration_id"],
                image_ms=spec["now_ms"],
                error_ms=0,
                sha256=R.save(path / f"eye{i}.gray", image.tobytes(), verify),
            )
            for i, (c, image) in enumerate(zip(cameras, exp.images, strict=True))
        ],
        feedback=expected["feedback"],
    )
    reference = R.save(path / "tracking.json", canonical(metadata) + b"\n", verify)
    review = L.review(path, row["plan"]["marker_mm"])
    if (
        canonical(review["result"]) != canonical(expected)
        or review["capture_sha256"] != receipt
        or review["tracking_sha256"] != reference
        or T.sensor(cameras, exp) != row["sources"][F.view(key)]
    ):
        raise ValueError("servo recording changed the observation")
    check = R.save(path / "review.json", canonical(review) + b"\n", verify)
    previews = O.preview(path, cameras, exp.depth, verify)
    for i, im in enumerate(exp.images):
        name = f"eye{i}.png"
        previews[name] = D.png(path / name, im, verify)
    return dict(
        capture_folder=path.name,
        capture_sha256=receipt,
        tracking_sha256=reference,
        review_sha256=check,
        previews=previews,
        result=expected,
        residual_mm=row["residual_mm"][key],
    )


def example(folder, expected, b, pilot, profile, part, keys, verify):
    i = expected["index"]
    name = f"servo-{part}-{i}"
    centers = T.W.layouts()[0]["relocated"]
    row, payload = T.evaluate(part, i, b, pilot, profile, centers, collect=True)
    if not payload or canonical(row) != canonical(expected):
        raise ValueError("changed servo replay")
    T.vector(row, part, pilot, profile)
    item, choice, _, obs, *_ = payload
    read = row["measurements"][T.RAW]
    trace, impact = G.replay(item, choice.release, read["transfer"])
    marker = row["plan"]["marker_mm"]
    observations = {
        key: write(folder / (name + "-" + key), row, key, payload, verify)
        for key in keys
    }
    data = dict(
        format="held-servo-example-v1",
        scope="synthetic",
        pilot=pilot,
        approval=False,
        id=name,
        part=part,
        index=i,
        scene=row["scene"],
        radius_m=0.005,
        marker_world_mm=marker,
        marker_m=(np.array(T.I.DESTINATION) + np.r_[marker, 0] * 0.001).tolist(),
        plan=row["plan"],
        trace=trace,
        impact=impact,
        followup=list(obs.followup),
        measured=read,
        observations=observations,
        layout_mm=centers,
        yaw_intervention_rad=F.LARGE,
        projection_max_px=row["projection_max_px"],
        pulse_start_ms=T.I.PUSH_START,
        pulse_duration_ms=T.I.PUSH_LENGTH,
        **G.frame(item),
    )
    file = name + ".json"
    return dict(
        id=name,
        file=file,
        sha256=R.save(folder / file, canonical(data) + b"\n", verify),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.O.arguments(p)
    p.add_argument("output", type=Path)
    p.add_argument("--part", choices=("matched", "appearance"), default="matched")
    p.add_argument("--index", type=int)
    p.add_argument(
        "--conditions",
        nargs="+",
        choices=F.CASES,
        default=("nominal", "moved", "coupled", "common"),
    )
    a = p.parse_args()
    cv.setNumThreads(1)
    b = T.O.E.Readers.load()
    profile = T.A.Profile.issued()
    rows, archive = T.load(a.root, a.part, b, a.pilot, profile)
    if a.index is not None:
        if not 0 <= a.index < len(rows) or not rows[a.index]["observed"]:
            p.error("expected an observed release")
        expected = rows[a.index]
    else:
        expected = select(rows)
    entry = example(
        a.output, expected, b, a.pilot, profile, a.part, a.conditions, a.verify
    )
    result = dict(
        format="held-servo-examples-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        archive=archive,
        part=a.part,
        episodes=[entry],
    )
    print(
        R.save(a.output / "index.json", canonical(result) + b"\n", a.verify),
        entry["id"],
    )


if __name__ == "__main__":
    main()
