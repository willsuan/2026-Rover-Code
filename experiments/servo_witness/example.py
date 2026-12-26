"""Regenerate one held scene and replay all telemetry interventions over four image sets."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv
from optical_release.reader import save
from rover_replay.records import canonical, digest, parse
from . import demo as D, fixture as F, reader as R, trial as T


def recheck(folder, episode, expected):
    """Only measured inputs enter the reviewer. Compare the sealed outcomes afterward."""
    windows = {}
    for key in F.RENDERED:
        entry = episode["observations"][key]
        receipt, tracking, window, feedback = R.load(
            folder / entry["capture_folder"], episode["marker_world_mm"]
        )
        if (
            receipt != entry["capture_sha256"]
            or tracking != entry["tracking_sha256"]
            or feedback != expected[key]["feedback"]
        ):
            raise ValueError("changed replay capture")
        windows[key] = window
    records = {}
    for k in F.CASES:
        view = F.view(k)
        measured = windows[view].evaluate(expected[k]["feedback"])
        if canonical(measured) != canonical(expected[k]):
            raise ValueError("changed telemetry comparison")
        records[k] = dict(exposure=view, result=measured)
    return records


def build(folder, part, index, verify):
    b = T.O.E.Readers.load()
    profile = T.A.Profile.issued()
    layout, receipt = T.W.layouts()
    row, _ = T.evaluate(part, index, b, False, profile, layout["relocated"])
    if not row["observed"]:
        raise ValueError("no receiving observation at this start")
    # A second simulation independently checks the original decision and trajectory.
    entry = D.example(folder, row, b, False, profile, part, F.RENDERED, verify)
    raw = (folder / entry["file"]).read_bytes()
    if digest(raw) != entry["sha256"]:
        raise ValueError("changed episode file")
    episode = parse(raw)
    return dict(
        format="held-servo-one-scene-v1",
        scope="synthetic",
        approval=False,
        layout_sha256=receipt,
        episode=entry,
        controls=recheck(folder, episode, row["observed"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--part", choices=("matched", "appearance"), default="matched")
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if not 0 <= a.index < T.SIZES[a.part]:
        p.error("expected a held scene index")
    cv.setNumThreads(1)
    d = build(a.folder, a.part, a.index, a.verify)
    print(save(a.folder / "example.json", canonical(d) + b"\n", a.verify))
    for k, v in d["controls"].items():
        answer = v["result"]
        gate = answer["diagnostics"]["history"]
        print(
            k,
            answer["methods"]["independent"]["state"],
            answer["methods"]["history"]["state"],
            gate["reason"],
            f"{gate['wait_ms']} ms",
        )


if __name__ == "__main__":
    main()
