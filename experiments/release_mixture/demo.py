"""Recreate selected near-threshold decisions with the measured depth bytes."""

from __future__ import annotations
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from active_grasp import demo as A
from grip_depth.contact import DESTINATION
from optical_release import demo as O, reader as R
from rover_replay.records import canonical

from . import reader as M, score as S, trial as T


def options(rows):
    labels = ("boundary", "false_confirmation", "rejection", "recovered")
    candidates = {k: [] for k in labels}
    for row in rows:
        m = S.read(row)
        v = m.get("truth")
        if (
            not v
            or not v["settled"]
            or not m["jaw"]
            or m["view"]["status"] != "available"
        ):
            continue
        hit = v["hit"]
        d = v["distance_mm"]
        states = row["review"]["states"]
        score = row["review"]["position_score"]["shaft"]
        interval = states["jaw_interval"] == "confirmed"
        empirical = states["shaft_5"] == "confirmed"
        if S.in_band(row):
            candidates["boundary"].append(((-abs(d - 5),), row))
        if not hit and (interval or empirical or states["jaw_optical"] == "confirmed"):
            candidates["false_confirmation"].append(
                ((int(interval or empirical), score), row)
            )
        if (
            not hit
            and states["jaw_prediction"] == "confirmed"
            and states["jaw_interval"] == "outside"
            and not empirical
        ):
            candidates["rejection"].append(((-abs(d - 6),), row))
        if hit and not interval and empirical:
            candidates["recovered"].append(((d,), row))
    seen = set()
    for label, items in candidates.items():
        for _, row in sorted(items, key=lambda pair: pair[0], reverse=True):
            if row["index"] not in seen:
                seen.add(row["index"])
                yield label, row
                break


def example(folder, part, expected, label, b, pilot, limits, distribution, verify):
    i = expected["index"]
    name = f"mixture-{part}-{i}-{label}"
    row, payload = T.evaluate(part, i, b, pilot, limits, distribution)
    if payload is None or canonical(row) != canonical(expected):
        raise ValueError("different blind release")
    T.vector(row, part, pilot, limits, distribution)
    item, choice, _, _, obs, eyes, depth = payload
    measured = S.read(row)
    goal = row["plan"]["marker_mm"]
    if not measured.get("view"):
        raise ValueError("a receiving window is required")
    out = folder / name
    key = O.capture(
        out, name, eyes, depth, obs.timestamps(), measured["slides"], verify
    )
    previews = O.preview(out, eyes, depth, verify)
    actual = M.review(out, goal)
    cloud = distribution.positions(measured["view"])
    states = row["review"]["states"]
    if (
        actual["capture"] != key
        or actual["empirical"]["position_score"] != row["review"]["position_score"]
        or any(v != states[k] for k, v in actual["empirical"]["decisions"].items())
        or actual["optical"]["view"]["estimates"]["paired"]
        != measured["view"]["estimates"]["paired"]
    ):
        raise ValueError("camera playback changed empirical decision")
    response = R.save(out / "review.json", canonical(actual) + b"\n", verify)
    trace, impact = A.replay(item, choice.release, measured["transfer"])
    doc = dict(
        format="receiving-mixture-example-v1",
        id=name,
        kind=label,
        scope="synthetic",
        approval=False,
        pilot=pilot,
        part=part,
        index=i,
        scene=row["scene"],
        plan=row["plan"],
        transfer=measured["transfer"],
        trace=trace,
        impact=impact,
        followup=list(obs.followup),
        pulse_start_ms=T.I.PUSH_START,
        pulse_duration_ms=T.I.PUSH_LENGTH,
        marker_m=(np.array(DESTINATION) + np.r_[goal, 0] * 0.001).tolist(),
        radius_m=0.005,
        marker_world_mm=goal,
        capture_folder=name,
        capture_sha256=key,
        review_sha256=response,
        previews=previews,
        review=row["review"],
        measured=measured,
        cloud_xy_mm={k: v.tolist() for k, v in cloud.items()}
        if cloud is not None
        else None,
        mass=distribution.mass.tolist() if cloud is not None else None,
        residuals=M.RESIDUALS,
        radius_mm=actual["optical"]["radius_mm"],
        **A.frame(item),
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
    T.O.arguments(p)
    p.add_argument("output", type=Path)
    p.add_argument("--part", choices=("matched", "appearance"), default="matched")
    p.add_argument("--index", type=int)
    a = p.parse_args()
    cv.setNumThreads(1)
    b = T.O.E.Readers.load()
    limits = R.issued()
    distribution = M.Empirical.issued()
    rows, key = T.load(a.root, a.part, b, a.pilot, limits, distribution)
    if a.index is not None and not 0 <= a.index < len(rows):
        p.error("index outside this group")
    chosen = [("selected", rows[a.index])] if a.index is not None else options(rows)
    examples = [
        example(
            a.output, a.part, row, label, b, a.pilot, limits, distribution, a.verify
        )
        for label, row in chosen
    ]
    doc = dict(
        format="receiving-mixture-examples-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        part=a.part,
        archive=key,
        episodes=examples,
    )
    print(
        R.save(a.output / "index.json", canonical(doc) + b"\n", a.verify),
        [x["id"] for x in examples],
    )


if __name__ == "__main__":
    main()
