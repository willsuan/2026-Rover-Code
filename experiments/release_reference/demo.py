"""Save synchronized references, measured grip frames and misleading corrections."""

from __future__ import annotations
import argparse
from copy import copy
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np
from active_grasp import demo as G
from optical_release import demo as O, reader as R
from rover_replay.records import canonical, digest

from . import trial as T, fixture as F, observer as A, capture as C


def choices(rows):
    candidates = {k: [] for k in ("correction", "occluded", "shared", "coupled")}
    for row in rows:
        if not row["observed"]:
            continue
        truth = row["measurements"][T.RAW]["truth"]
        if not truth["settled"]:
            continue

        def decision(k, method):
            return T.answer(row, k, method)

        def confirmed(k, method):
            return decision(k, method)["state"] == "confirmed"

        def distance(k, method):
            j = decision(k, method)["frame"]
            frame = row["observed"][k]["review"]["frames"][j]
            return frame["distance_mm"] if frame["distance_mm"] is not None else 0.0

        if (
            truth["hit"]
            and confirmed("both", "independent")
            and not confirmed("both", "raw")
        ):
            gain = distance("both", "raw") - distance("both", "independent")
            candidates["correction"].append((gain, "both", row))
        if (
            truth["hit"]
            and confirmed("nominal", "fallback")
            and decision("nominal", "checked")["reason"]
            in ("missing_plate", "missing_witness", "weak_geometry")
        ):
            blocked = sum(x["hidden"] for x in row["occlusion"]["nominal"])
            candidates["occluded"].append((blocked, "nominal", row))
        if (
            decision("shared", "independent")["reason"].startswith("arm_")
            and decision("shared", "checked")["reason"] == "accepted"
        ):
            wrong = confirmed("shared", "checked") and not truth["hit"]
            change = abs(distance("shared", "checked") - truth["distance_mm"])
            candidates["shared"].append(((int(wrong), change), "shared", row))
        if decision("coupled", "independent")["reason"] == "accepted":
            wrong = confirmed("coupled", "independent") and not truth["hit"]
            change = abs(distance("coupled", "independent") - truth["distance_mm"])
            candidates["coupled"].append(((int(wrong), change), "coupled", row))
    seen = set()
    for label, items in candidates.items():
        for _, key, row in sorted(items, key=lambda item: item[0], reverse=True):
            if row["index"] not in seen:
                seen.add(row["index"])
                yield label, key, row
                break


def png(path, image, verify):
    ok, data = cv.imencode(".png", image)
    if not ok:
        raise ValueError("cannot encode auxiliary preview")
    return R.save(path, data.tobytes(), verify)


def write(folder, name, cameras, depth, observed, slides, images, q, verify):
    times = observed.timestamps()
    capture = O.capture(folder, name, cameras, depth, times, slides, verify)
    _, spec, _ = R.load(folder)
    metadata = dict(
        schema=C.SCHEMA,
        source="synthetic",
        run_id=name,
        epoch=spec["epoch"],
        capture_sha256=capture,
        layout_sha256=A.M.LAYOUT,
        plate_id="plate",
        witness_id="base-witness",
        frames=[
            dict(
                sensor_id=c["sensor_id"],
                calibration_id=c["calibration_id"],
                image_ms=times[-1],
                error_ms=0,
                sha256=R.save(folder / f"eye{i}.gray", image.tobytes(), verify),
            )
            for i, (c, image) in enumerate(zip(cameras, images, strict=True))
        ],
        arm=dict(
            epoch=spec["epoch"],
            ms=times[-1],
            error_ms=0,
            seq=1,
            provenance="measured",
            referenced=[True] * 5,
            names=list(C.arm.NAMES),
            q_rad=q,
            sigma_rad=[F.SIGMA_RAD] * 5,
            survey_sha256=A.B.SURVEY,
        ),
    )
    C.sample(metadata, spec)
    auxiliary = R.save(folder / "references.json", canonical(metadata) + b"\n", verify)
    return capture, auxiliary


def record(folder, name, payload, goal, read, expected, verify):
    _, _, _, obs, cameras, z, images, q = payload
    path = folder / name
    capture, auxiliary = write(
        path, name, cameras, z, obs, read["slides"], images, q, verify
    )
    replay = C.inspect(path, goal)
    if (
        replay["capture_sha256"] != capture
        or replay["references_sha256"] != auxiliary
        or canonical(dict(replay["review"], views=None))
        != canonical(expected["review"])
        or T.sensor_key(cameras, images, q) != expected["sensors"]
    ):
        raise ValueError("reference replay did not reproduce the study")
    review = R.save(path / "review.json", canonical(replay) + b"\n", verify)
    previews = O.preview(path, cameras, z, verify)
    for i, v in enumerate(images):
        label = f"eye{i}.png"
        previews[label] = png(path / label, v, verify)
    return dict(
        capture_folder=name,
        capture_sha256=capture,
        references_sha256=auxiliary,
        review_sha256=review,
        previews=previews,
        review=expected["review"],
    )


def grip_frames(folder, name, trace, payload, transfer, verify):
    """Additional replay only. These early images never enter any decision."""
    item, choice, _, _, cameras, _, _, _ = payload
    desired = {s["ms"]: s for s in trace if s["phase"] in ("close", "lift", "arrive")}
    selected = {}

    class Instrumented(G.Gripper):
        def sense(self):
            observed = super().sense()
            if self.ms in desired:
                selected[self.ms] = (self, copy(self.data))
            return observed

    with patch.object(G.pick_trial, "Gripper", Instrumented):
        result = G.T.simulate(item, choice.release.choice.pick, choice.release.landing)
    if digest(canonical(result)) != transfer or set(selected) != set(desired):
        raise ValueError("gripper replay changed the motion")
    marks = F.corners(item.seed, "nominal")
    entries = []
    for ms, (sim, snapshot) in selected.items():
        state = desired[ms]
        if state["load_m"] != snapshot.geom_xpos[sim.item].tolist():
            raise ValueError("changed synchronization of grip evidence")
        previews = []
        for j, camera in enumerate(cameras):
            layer = F.layer(sim, snapshot, camera)
            image, visible = F.render(camera, item.seed, marks, j, layer)
            filename = f"{name}-{state['phase']}-{j}.png"
            previews.append(
                dict(
                    file=filename,
                    eye=j,
                    sha256=png(folder / filename, image, verify),
                    **visible,
                )
            )
        entries.append(dict(ms=ms, phase=state["phase"], previews=previews))
    return entries


def example(folder, label, key, expected, b, pilot, profile, part, verify):
    i = expected["index"]
    name = f"reference-{part}-{i}-{label}"
    keys = ("nominal", key) if key != "nominal" else ("nominal",)
    row, payload = T.evaluate(part, i, b, pilot, profile, collect=keys)
    if not payload or canonical(row) != canonical(expected):
        raise ValueError("different reference replay")
    T.vector(row, part, pilot, profile)
    read = row["measurements"][T.RAW]
    goal = row["plan"]["marker_mm"]
    item, choice, _, obs, *_ = payload["nominal"]
    trace, impact = G.replay(item, choice.release, read["transfer"])
    early = (
        grip_frames(folder, name, trace, payload["nominal"], read["transfer"], verify)
        if label == "correction"
        else []
    )
    observations = {
        k: record(
            folder, name + "-" + k, payload[k], goal, read, row["observed"][k], verify
        )
        for k in keys
    }
    doc = dict(
        format="receiving-reference-example-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        id=name,
        kind=label,
        condition=key,
        part=part,
        index=i,
        scene=row["scene"],
        radius_m=0.005,
        marker_world_mm=goal,
        marker_m=(np.array(T.I.DESTINATION) + np.r_[goal, 0] * 0.001).tolist(),
        plan=row["plan"],
        trace=trace,
        impact=impact,
        followup=list(obs.followup),
        early=early,
        measured=read,
        observations=observations,
        residual_mm={k: row["residual_mm"][k] for k in keys},
        occlusion={k: row["occlusion"][k] for k in keys},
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
    p.add_argument("--condition", choices=F.CASES, default="both")
    a = p.parse_args()
    cv.setNumThreads(1)
    b = T.O.E.Readers.load()
    profile = A.Profile.issued()
    rows, archive = T.load(a.root, a.part, b, a.pilot, profile)
    if a.index is not None and not 0 <= a.index < len(rows):
        p.error("index outside cohort")
    selected = (
        [("selected", a.condition, rows[a.index])]
        if a.index is not None
        else choices(rows)
    )
    examples = [
        example(a.output, k, key, row, b, a.pilot, profile, a.part, a.verify)
        for k, key, row in selected
    ]
    doc = dict(
        format="receiving-reference-examples-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        archive=archive,
        part=a.part,
        episodes=examples,
    )
    print(
        R.save(a.output / "index.json", canonical(doc) + b"\n", a.verify),
        [v["id"] for v in examples],
    )


if __name__ == "__main__":
    main()
