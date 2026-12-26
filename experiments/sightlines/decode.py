"""Render the selected virtual exposures. Measure the original decoder without retuning."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from optical_release import reader
from rover_replay.records import canonical, digest, parse
from .limit import GEOMETRY
from .scenes import PARTS, SCOPE, base, snapshots

LIMIT = "02a1d03f1cba1a4fb873330fc1837e1d412d97bf387924126c118ac95adfd2da"


def read_trial(row, item, sim, state, cameras, target):
    view = target["options"][1]
    request = row["additional"]["request"]
    if (
        (target["eye"], target["code"]) != (request["eye"], request["code"])
        or not target["selected"]
        or view["radius"] != 50
        or np.linalg.norm(view["shift"]) > 50 + 1e-8
    ):
        raise ValueError("unmatched target")
    # Only the selected camera is rendered in an extra exposure.
    layers = [
        base.F.layer(sim, state, c) if i == target["eye"] else None
        for i, c in enumerate(cameras)
    ]
    same, pictures = base.V.virtual(
        sim, state, cameras, layers, item.seed, request, collect=True
    )
    # Decoded centers are tuples in memory and arrays in the archived JSON.
    if canonical(same) != canonical(row["additional"]):
        raise ValueError("changed reference exposure")
    other, oracle = base.V.virtual(
        sim,
        state,
        cameras,
        layers,
        item.seed,
        dict(request, shift_mm=view["shift"]),
        collect=True,
    )
    if other["repeat"] != same["repeat"] or not np.array_equal(
        pictures["repeat"][1], oracle["repeat"][1]
    ):
        raise ValueError("the noise control changed")
    captures = {k: same[k] for k in ("repeat", "translated")}
    captures["least_ink_hidden"] = other["translated"]
    frames = dict(pictures, least_ink_hidden=oracle["translated"])
    if view["shift"] == [0.0, 0.0] and not np.array_equal(
        frames["repeat"][1], frames["least_ink_hidden"][1]
    ):
        raise ValueError("zero movement changed the image")
    return dict(
        part=target["part"],
        index=row["index"],
        code=target["code"],
        eye=target["eye"],
        captures=captures,
        digests={k: digest(v[1].tobytes()) for k, v in frames.items()},
        shifts=[request["shift_mm"], view["shift"]],
        hidden=[target["options"][0]["value"], target["requested"], view["value"]],
    )


def compare(rows):
    counts = {
        name: [r["index"] for r in rows if r["captures"][name]["readable"]]
        for name in ("repeat", "translated", "least_ink_hidden")
    }
    gains = {
        k: sorted(set(counts["least_ink_hidden"]) - set(counts[k]))
        for k in ("repeat", "translated")
    }
    losses = {
        k: sorted(set(counts[k]) - set(counts["least_ink_hidden"]))
        for k in ("repeat", "translated")
    }
    return dict(
        n=len(rows),
        readable=counts,
        gains=gains,
        losses=losses,
        samples_with_less_hidden_ink=sum(
            r["hidden"][1] - r["hidden"][2] > 1e-6 for r in rows
        ),
        mean=np.mean([r["hidden"] for r in rows], axis=0).tolist() if rows else None,
    )


def build(root, limits):
    blob = limits.read_bytes()
    if digest(blob) != LIMIT:
        raise ValueError("different set of optimal views")
    data = parse(blob)
    if data["geometry"] != GEOMETRY:
        raise ValueError("unexpected geometry")
    targets = {(r["part"], r["index"]): r for r in data["items"] if r["selected"]}
    rows = []
    for part, _, r, item, sim, state, cameras in snapshots(root):
        selected = targets.pop((part, r["index"]))
        entry = read_trial(r, item, sim, state, cameras, selected)
        print(
            part,
            r["index"],
            [v["readable"] for v in entry["captures"].values()],
            flush=True,
        )
        rows.append(entry)
    if targets:
        raise ValueError("missing extra exposure")
    summary = {part: compare([r for r in rows if r["part"] == part]) for part in PARTS}
    for k, v in summary.items():
        print(k, v)
    return dict(
        **SCOPE, format="shadow-exposures-1", limits=LIMIT, items=rows, summary=summary
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("limits", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    result = build(a.root, a.limits)
    print(reader.save(a.output, canonical(result) + b"\n", a.verify))


if __name__ == "__main__":
    main()
