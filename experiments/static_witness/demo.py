"""Export synthetic before/after depth evidence and misleading landmark replays."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv
import numpy as np
from active_grasp import demo as trace
from optical_release.reader import save
from rover_replay.records import canonical, digest

from servo_witness import demo as servo, fixture as F

from . import evidence as E, reader as Y, trial as T


def selected(rows):
    """Choose illustrative examples only after the frozen decisions are known."""
    pools = {"veto": [], "unresolved": [], "moving": []}
    for row in rows:
        if not row["observed"]:
            continue
        truth = row["measurements"][T.S.RAW]["truth"]
        if not truth or not truth["settled"]:
            continue
        current = row["observed"]

        def state(k, m):
            return current[k]["methods"][m]["state"]

        def support(k):
            return current[k]["gates"]["learned"]["reason"]

        def wrong(k, m):
            return int(not truth["hit"] and state(k, m) == "confirmed")

        if state("common", "history") == "withheld":
            continue
        false = wrong("common", "history")
        healthy = state("moved", "learned") == (
            "confirmed" if truth["hit"] else "outside"
        )
        margin = abs(truth["distance_mm"] - 5)
        if support("common") == "supports_identity":
            pools["veto"].append(
                ((false, healthy, margin), row, ("nominal", "common", "moved"))
            )
        if (
            state("common", "learned") != "withheld"
            and state("common", "strict_learned") == "withheld"
        ):
            pools["unresolved"].append(
                ((false, not row["obstacles"], margin), row, ("common", "moved"))
            )
        if row["sources"]["moving_common"] != row["sources"]["coupled"]:
            admitted = (
                support("common") == "supports_identity"
                and support("moving_common") == "supports_correction"
            )
            lost = (
                support("moved") == "supports_correction"
                and support("moving_moved") == "supports_identity"
            )
            if admitted or lost:
                pools["moving"].append(
                    (
                        (wrong("moving_common", "learned"), admitted, lost, margin),
                        row,
                        ("common", "moving_common", "moved", "moving_moved"),
                    )
                )
    examples = []
    for k, entries in pools.items():
        if entries:
            _, row, keys = max(entries, key=lambda e: e[0])
            examples.append((k, row, keys))
    if not examples:
        first = next(r for r in rows if r["observed"])
        examples.append(("sample", first, ("common", "moved")))
    return examples


def prior(folder, item, row, verify):
    spec, payload = item.images()
    if (
        digest(canonical(spec)) != row["plan"]["capture"]
        or digest(payload) != spec["sha256"]
    ):
        raise ValueError("changed pre-pickup history")
    # Link both sensor packets by one anonymous ID. No scene index or seed
    # is included in the synthetic camera metadata.
    spec = dict(spec, run_id="hold-" + row["receipt"][:20])
    save(folder / "frames.npz", payload, verify)
    return save(folder / "capture.json", canonical(spec) + b"\n", verify)


def measured(path, row, key, payload, verify):
    # The servo exporter writes a single channel at a time. Bind its actual
    # rendered stream explicitly, including the displaced-obstacle images.
    stream = T.exposure(key)
    condition = "small" if key == "small_common" else T.mode(key)
    view = F.view(condition)
    exposure = payload[5][stream]
    reference = row["observed"][key]["reference"]
    observation = dict(
        row,
        observed={condition: reference},
        sources={view: row["sources"][stream]},
        residual_mm={condition: row["residual_mm"][key]},
    )
    packet = (*payload[:5], {view: exposure})
    return servo.write(path, observation, condition, packet, verify)


def export(folder, prefix, row, key, payload, model, before, before_sha, pilot, verify):
    path = folder / (prefix + "-" + key)
    entry = measured(path, row, key, payload, verify)
    if key.startswith("missing_"):
        before, before_sha = None, None
    binding = Y.bind(before_sha, entry["capture_sha256"], entry["tracking_sha256"])
    bound = save(path / "static.json", canonical(binding) + b"\n", verify)
    goal = row["plan"]["marker_mm"]
    review = Y.review(before, path, goal, model, pilot)
    if (
        canonical(review["result"]) != canonical(row["observed"][key])
        or review["observation_sha256"] != bound
    ):
        raise ValueError("changed standalone registration decision")
    recorded = save(path / "comparison.json", canonical(review) + b"\n", verify)
    _, old, window, _ = Y.load(before, path, goal)
    before_cloud = E.clouds(*old, 9) if old else None
    current = E.clouds(*window.inputs[:2], 5)
    points = dict(
        before=[p.points.tolist() for p in before_cloud] if before_cloud else None,
        after=[p.points.tolist() for p in current],
        crop=[p.without_exclusion().points.tolist() for p in current],
    )
    return dict(
        entry,
        result=review["result"],
        static_sha256=bound,
        comparison_sha256=recorded,
        before_folder=before.name if before else None,
        clouds_mm=points,
    )


def intervention(key):
    """Evaluator-only world rotations for overlaying the synthetic readings."""
    kind = T.mode(key)
    yaw = F.SMALL if kind == "small_common" else F.LARGE
    marked = kind in ("common", "coupled", "small_common")
    angle = yaw if kind == "moved" else -yaw if marked else 0.0
    return dict(
        lens_yaw_rad=yaw if kind == "moved" else 0.0,
        print_yaw_rad=-yaw if marked else 0.0,
        obstacle_yaw_rad=angle if key in T.MOVING else 0.0,
        encoder_offset_rad=yaw if marked else 0.0,
        log_offset_rad=yaw if kind in ("common", "small_common") else 0.0,
    )


def example(folder, kind, expected, keys, inputs, model, pilot, part, verify):
    index = expected["index"]
    prefix = f"static-{part}-{index}-{kind}"
    row, payload = T.evaluate(part, index, inputs, pilot, collect=True)
    if payload is None or canonical(row) != canonical(expected):
        raise ValueError("changed offline release")
    T.vector(row, part, pilot, inputs)
    item, choice, _, obs, *_ = payload
    before = folder / (prefix + "-before")
    receipt = prior(before, item, row, verify)
    captured = {
        k: export(
            folder, prefix, row, k, payload, model, before, receipt, pilot, verify
        )
        for k in keys
    }
    read = row["measurements"][T.S.RAW]
    path, impact = trace.replay(item, choice.release, read["transfer"])
    marker = row["plan"]["marker_mm"]
    episode = dict(
        format="static-depth-example-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        id=prefix,
        part=part,
        index=index,
        kind=kind,
        scene=row["scene"],
        radius_m=0.005,
        marker_world_mm=marker,
        marker_m=(np.array(T.O.I.DESTINATION) + np.r_[marker, 0] * 0.001).tolist(),
        plan=row["plan"],
        trace=path,
        impact=impact,
        followup=list(obs.followup),
        measured=read,
        observations=captured,
        sensor_interventions={k: intervention(k) for k in keys},
        before_sha256=receipt,
        features=list(E.NAMES),
        model_sha256=inputs.model_sha256,
        layout_mm=inputs.centers,
        yaw_intervention_rad=F.LARGE,
        pulse_start_ms=T.O.I.PUSH_START,
        pulse_duration_ms=T.O.I.PUSH_LENGTH,
        **trace.frame(item),
    )
    name = prefix + ".json"
    return dict(
        id=prefix,
        kind=kind,
        file=name,
        sha256=save(folder / name, canonical(episode) + b"\n", verify),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.arguments(p)
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument(
        "--standalone",
        action="store_true",
        help="rebuild one selected start into the first folder without a study archive",
    )
    p.add_argument("--part", choices=("matched", "appearance"), default="matched")
    p.add_argument("--index", type=int)
    p.add_argument("--conditions", nargs="+", choices=T.CASES)
    a = p.parse_args()
    if a.conditions and a.index is None:
        p.error("explicit conditions require an observed index")
    cv.setNumThreads(1)
    inputs = T.Inputs.load(a.model, a.pilot)
    if a.standalone:
        if a.output is not None or a.index is None:
            p.error("standalone mode expects one output folder and an index")
        sizes = T.G.PILOT_SIZES if a.pilot else T.G.SIZES
        if not 0 <= a.index < sizes[a.part]:
            p.error("expected a study index")
        a.output = a.root
        archive = None
        chosen, _ = T.evaluate(a.part, a.index, inputs, a.pilot)
    else:
        if a.output is None:
            p.error("archive mode expects a study folder and an output folder")
        rows, archive = T.load(a.root, a.part, inputs, a.pilot)
        if a.index is None:
            targets = selected(rows)
        elif 0 <= a.index < len(rows):
            chosen = rows[a.index]
        else:
            p.error("expected a study index")
    if a.index is not None:
        if not chosen["observed"]:
            p.error("expected an observed release")
        keys = a.conditions or ("nominal", "common", "moved")
        if len(set(keys)) != len(keys):
            p.error("duplicate condition")
        targets = [("selected", chosen, keys)]
    episodes = [
        example(a.output, kind, row, keys, inputs, a.model, a.pilot, a.part, a.verify)
        for kind, row, keys in targets
    ]
    doc = dict(
        format="static-depth-examples-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        archive=archive,
        standalone=a.standalone,
        part=a.part,
        episodes=episodes,
    )
    print(save(a.output / "index.json", canonical(doc) + b"\n", a.verify))
    for entry in episodes:
        print(entry)


if __name__ == "__main__":
    main()
