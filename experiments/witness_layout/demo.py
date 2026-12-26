"""Preserve matching receiving exposures, decisions, counterexamples and traces."""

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

STRICT = "independent"


def choices(rows):
    bins = {
        k: [] for k in ("recovered", "coupled", "shared", "view", "blocked", "retained")
    }
    for row in rows:
        read = row["measurements"][T.RAW]
        if not read or not read["truth"] or not read["truth"]["settled"]:
            continue
        hit = read["truth"]["hit"]

        def answer(key, method=STRICT, name="relocated"):
            return T.verdict(row, name, key, method)

        def wrong(key, method):
            return not hit and answer(key, method)["state"] == "confirmed"

        def change(key, method):
            j = answer(key, method)["frame"]
            v = row["observed"]["relocated"][key]["review"]["frames"][j]
            d = v["distance_mm"]
            return abs(d - read["truth"]["distance_mm"]) if d is not None else 0.0

        missing = row["hidden"]["native"]
        blocked = sum(sum(v["solids"].values()) for v in missing)
        if (
            hit
            and blocked
            and answer("both", name="native")["reason"] == "missing_witness"
            and answer("both")["state"] == "confirmed"
        ):
            bins["recovered"].append((blocked, "both", row))
        if answer("coupled")["reason"] == "accepted":
            bins["coupled"].append(
                (
                    (
                        int(wrong("coupled", STRICT)),
                        int(answer("coupled", name="native")["reason"] != "accepted"),
                        change("coupled", STRICT),
                    ),
                    "coupled",
                    row,
                )
            )
        if (
            answer("shared")["reason"].startswith("arm_")
            and answer("shared", "checked")["reason"] == "accepted"
        ):
            bins["shared"].append(
                (
                    (int(wrong("shared", "checked")), change("shared", "checked")),
                    "shared",
                    row,
                )
            )
        view = row["additional"]
        if view and blocked:
            if view["translated"]["readable"] and not view["repeat"]["readable"]:
                bins["view"].append((blocked, "nominal", row))
            if not view["translated"]["readable"] and not view["repeat"]["readable"]:
                bins["blocked"].append((blocked, "nominal", row))
        if hit and answer("both")["state"] == "withheld":
            hidden = sum(sum(v["solids"].values()) for v in row["hidden"]["relocated"])
            bins["retained"].append((hidden, "both", row))
    seen = set()
    for label, entries in bins.items():
        for _, key, row in sorted(entries, key=lambda v: v[0], reverse=True):
            if row["index"] not in seen:
                seen.add(row["index"])
                yield label, key, row
                break


def write(folder, name, layout, payload, slides, verify):
    _, _, _, obs, cameras, z, images, q = payload
    times = obs.timestamps()
    receipt = O.capture(folder, name, cameras, z, times, slides, verify)
    _, spec, _ = R.load(folder)
    _, identity = L.identity(layout)
    header = dict(
        format=L.FORMAT,
        source="synthetic",
        run_id=name,
        epoch=spec["epoch"],
        capture_sha256=receipt,
        layout=layout,
        layout_sha256=identity,
        frames=[
            dict(
                sensor_id=c["sensor_id"],
                calibration_id=c["calibration_id"],
                image_ms=times[-1],
                error_ms=0,
                sha256=R.save(folder / f"eye{i}.gray", im.tobytes(), verify),
            )
            for i, (c, im) in enumerate(zip(cameras, images, strict=True))
        ],
        arm=dict(
            epoch=spec["epoch"],
            ms=times[-1],
            error_ms=0,
            seq=1,
            provenance="measured",
            referenced=[True] * 5,
            names=list(L.C.arm.NAMES),
            q_rad=q,
            sigma_rad=[T.F.SIGMA_RAD] * 5,
            survey_sha256=T.A.B.SURVEY,
        ),
    )
    L.sample(header, spec, receipt)
    refs = R.save(folder / "witness.json", canonical(header) + b"\n", verify)
    return receipt, refs


def resolved(review):
    """Pair by actual frame measurement, independent of local memoization order."""
    values = {}
    for k, raw in review["methods"].items():
        j = raw["frame"]
        frame = None if j is None else review["frames"][j]
        if frame is not None and k in ("raw", "plate", "witness", "checked", "margin"):
            # Another control may or may not request a diagnostic for this frame.
            frame = dict(frame, arm=None)
        values[k] = dict(raw, frame=frame)
    return dict(review, methods=values, views=None, frames=None)


def record(folder, name, layout, expected, payload, read, goal, verify):
    stream = f"{name}-{layout}"
    path = folder / stream
    key, aux = write(path, name, layout, payload, read["slides"], verify)
    current = L.review(path, goal)
    _, _, _, _, eyes, z, images, q = payload
    if (
        current["capture_sha256"] != key
        or current["reference_sha256"] != aux
        or T.prior.sensor_key(eyes, images, q) != expected["sensors"]
        or canonical(resolved(current["review"]))
        != canonical(resolved(expected["review"]))
    ):
        raise ValueError("witness review does not reproduce paired measurements")
    report = R.save(path / "review.json", canonical(current) + b"\n", verify)
    previews = {}
    for i, image in enumerate(images):
        filename = f"eye{i}.png"
        previews[filename] = D.png(path / filename, image, verify)
    if layout == "native":
        previews.update(O.preview(path, eyes, z, verify))
    return dict(
        capture_folder=stream,
        capture_sha256=key,
        reference_sha256=aux,
        review_sha256=report,
        previews=previews,
        review=expected["review"],
    )


def example(folder, label, key, expected, b, pilot, profile, layout, part, verify):
    i = expected["index"]
    name = f"placement-{part}-{i}-{label}"
    row, payload = T.evaluate(part, i, b, pilot, profile, layout, collect=(key,))
    if canonical(row) != canonical(expected):
        raise ValueError("witness replay changed the paired transfer")
    T.vector(row, part, pilot, profile)
    read = row["measurements"][T.RAW]
    goal = row["plan"]["marker_mm"]
    item, choice, _, obs, *_ = payload["native", key]
    trace, impact = G.replay(item, choice.release, read["transfer"])
    streams = {
        k: record(
            folder,
            name,
            k,
            row["observed"][k][key],
            payload[k, key],
            read,
            goal,
            verify,
        )
        for k in F.LAYOUTS
    }
    if len({v["capture_sha256"] for v in streams.values()}) != 1:
        raise ValueError("different depth or gripper capture")
    additional = None
    if key == "nominal" and row["additional"]:
        images = {}
        for kind, (camera, pixels) in payload["additional"].items():
            file = f"{name}-{kind}.png"
            images[kind] = dict(
                file=file, sha256=D.png(folder / file, pixels, verify), camera=camera
            )
        additional = dict(
            note="Hypothetical camera shift on a frozen scene. No actuation.",
            **row["additional"],
            images=images,
        )
    doc = dict(
        format="paired-witness-example-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        id=name,
        kind=label,
        condition=key,
        part=part,
        index=i,
        scene=row["scene"],
        layout_mm=layout,
        radius_m=0.005,
        marker_world_mm=goal,
        marker_m=(np.array(T.I.DESTINATION) + np.r_[goal, 0] * 0.001).tolist(),
        plan=row["plan"],
        trace=trace,
        impact=impact,
        followup=list(obs.followup),
        measured=read,
        observations=streams,
        residual_mm={k: row["residual_mm"][k][key] for k in F.LAYOUTS},
        nominal_hidden_ink=row["hidden"],
        additional=additional,
        pulse_start_ms=T.I.PUSH_START,
        pulse_duration_ms=T.I.PUSH_LENGTH,
        **G.frame(item),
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
    p.add_argument("--condition", choices=T.F.CASES, default="both")
    a = p.parse_args()
    cv.setNumThreads(1)
    profile = T.A.Profile.issued()
    b = T.O.E.Readers.load()
    layout, receipt = T.layouts()
    rows, archive = T.load(a.root, a.part, b, a.pilot, profile, receipt)
    if a.index is not None:
        if not 0 <= a.index < len(rows) or not rows[a.index]["observed"]["native"]:
            p.error("expected an observed release")
        selected = [("selected", a.condition, rows[a.index])]
    else:
        selected = choices(rows)
    episodes = [
        example(a.output, k, key, row, b, a.pilot, profile, layout, a.part, a.verify)
        for k, key, row in selected
    ]
    result = dict(
        format="paired-witness-examples-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        archive=archive,
        layout=receipt,
        part=a.part,
        episodes=episodes,
    )
    print(
        R.save(a.output / "index.json", canonical(result) + b"\n", a.verify),
        [v["id"] for v in episodes],
    )


if __name__ == "__main__":
    main()
