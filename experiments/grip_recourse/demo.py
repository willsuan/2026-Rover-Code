"""Render observed contact alternatives using the exact recorded simulation."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import cv2 as cv
import numpy as np
from active_grasp import demo, sensors
from grasp_revisit import recording
from grip_depth.contact import DESTINATION
from rover_replay.records import canonical, digest

from . import trial as T


def select(folder, b, pilot):
    candidates = {
        k: []
        for k in (
            "recovered",
            "failed",
            "missed",
            "reranked",
            "less_accurate",
            "sensitive",
            "held",
        )
    }
    for p in ("matched", "appearance", "small"):
        rows, _ = T.load(folder, p, b, pilot)
        for row in rows:
            for key in T.conditions(p):
                plan = row["observations"][key]["plan"]
                indices = plan["choices"]
                if not plan["withheld"]:
                    continue

                def add(label, weight=0):
                    candidates[label].append((weight, p, key, row))

                if not plan["candidates"]:
                    add("held")
                    continue
                best = T.selected(row, key, "robust")
                first = T.selected(row, key, "first")
                ranked = T.selected(row, key, "ranked")
                if not ranked["verified"] or not first["verified"]:
                    add("failed", int(best is not None and not best["verified"]))
                if best is None:
                    add("sensitive")
                    continue
                if not best["verified"]:
                    continue
                if first["verified"]:
                    if first["error_mm"] > 5 >= best["error_mm"]:
                        add("reranked", first["error_mm"] - best["error_mm"])
                    if best["error_mm"] > 5 >= first["error_mm"]:
                        add("less_accurate", best["error_mm"] - first["error_mm"])
                if best["error_mm"] > 5:
                    add("missed", best["error_mm"])
                    continue
                original = plan["withheld"]["pick"]["chosen"]
                replacement = plan["candidates"][indices["robust"]]["pick"]["chosen"]
                delta = np.linalg.norm(
                    np.subtract(original["point"], replacement["point"])
                )
                add("recovered", delta)
    seen = set()
    for label, choices in candidates.items():
        for _, part, key, row in sorted(choices, key=lambda v: -v[0]):
            seed = row["scene"]["seed"]
            if seed not in seen:
                seen.add(seed)
                yield label, part, key, row["index"], row
                break


def capture(folder, views, verify):
    spec, rgb, z = views
    blob = io.BytesIO()
    np.savez(blob, rgb=rgb, depth=z)
    payload = blob.getvalue()
    if digest(payload) != spec["sha256"]:
        raise ValueError("recreated capture differs")
    recording.save(folder / "frames.npz", payload, verify)
    return recording.save(folder / "capture.json", canonical(spec) + b"\n", verify)


def example(folder, label, part, key, index, expected, readers, pilot, verify):
    item = T.fixture(part, index, pilot)
    row, (calls, inputs) = T.evaluate(index, item, part, readers)
    T.vector(row, part)
    if expected is not None and canonical(row) != canonical(expected):
        raise ValueError("different contact or outcome")
    sample = row["observations"][key]
    name = f"contact-{part}-{key}-{index}"
    frames = sample["plan"]["grip"]["frames"]
    spec, color, depth = inputs[key]
    seen = recording.prepare(spec, color, depth)
    shifted = sensors.perturb(item, depth, 0.25) if frames == 9 else None
    observations = demo.views(
        folder,
        name,
        seen,
        frames,
        color,
        depth,
        readers.bundle.model,
        verify,
        shifted=shifted,
    )
    stream = name + "-capture"
    sha = capture(folder / stream, inputs[key], verify)
    mapping = {}
    branches = []
    for method, d in calls[key].items():
        mapping[method] = None
        if not d.proposed:
            continue
        command = T.command(d)
        prior = next(
            (i for i, v in enumerate(branches) if v["command"] == command), None
        )
        if prior is not None:
            mapping[method] = prior
            continue
        outcome = T.selected(row, key, method)
        trace, impact = (
            demo.replay(item, d, outcome["transfer"])
            if outcome["mechanical"]
            else ([], None)
        )
        mapping[method] = len(branches)
        if outcome["verified"]:
            xy = np.asarray(trace[-1]["load_m"][:2]) - DESTINATION[:2]
            if (
                abs(np.linalg.norm(xy * 1000 - row["marker_mm"]) - outcome["error_mm"])
                > 1e-7
            ):
                raise ValueError("different marker distance")
        branches.append(
            dict(command=command, outcome=outcome, trace=trace, impact=impact)
        )
    marker = (np.array(DESTINATION) + np.r_[row["marker_mm"], 0.0] * 0.001).tolist()
    doc = dict(
        format="alternative-contact-example-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        id=name,
        kind=label,
        part=part,
        condition=key,
        index=index,
        scene=row["scene"],
        marker_m=marker,
        radius_m=0.005,
        marker_world_mm=row["marker_mm"],
        plan=sample["plan"],
        views=observations,
        branches=branches,
        indices=mapping,
        capture_folder=stream,
        capture_sha256=sha,
        **demo.frame(item),
    )
    file = name + ".json"
    return dict(
        id=name,
        kind=label,
        file=file,
        sha256=recording.save(folder / file, canonical(doc) + b"\n", verify),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.arguments(p)
    p.add_argument("--archive", type=Path)
    p.add_argument("--part", choices=("matched", "appearance", "small"))
    p.add_argument("--index", type=int)
    p.add_argument("--condition", choices=("nominal", "pattern"), default="nominal")
    a = p.parse_args()
    cv.setNumThreads(1)
    b = T.estimate.Readers.load()
    if a.archive and a.part is None and a.index is None and a.condition == "nominal":
        cases = select(a.archive, b, a.pilot)
    elif (
        a.archive is None
        and a.part is not None
        and a.index is not None
        and a.condition in T.conditions(a.part)
    ):
        cases = [("requested", a.part, a.condition, a.index, None)]
    else:
        p.error(
            "supply either an archive, or a part and index. Only small supports pattern"
        )
    entries = []
    for args in cases:
        entry = example(a.root, *args, b, a.pilot, a.verify)
        entries.append(entry)
        print(entry, flush=True)
    doc = dict(
        format="alternative-contacts-v1",
        pilot=a.pilot,
        scope="synthetic",
        approval=False,
        episodes=entries,
    )
    print(recording.save(a.root / "index.json", canonical(doc) + b"\n", a.verify))


if __name__ == "__main__":
    main()
