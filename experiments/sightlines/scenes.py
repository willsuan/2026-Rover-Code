"""Recover final snapshots with the same command, contacts, witnesses and labels."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import numpy as np

from grip_depth.pair_review import geometry
from optical_release import reader
from rover_replay.records import canonical, digest, parse
from witness_layout import trial as base, occlusion

BOUND = "f2d59717b5f97a59a0d649d1e14a3f402e0a92d1f018a51f8540b672517d98b3"
SCOPE = dict(scope="synthetic", approval=False, post_hoc=True)
PARTS = ("matched", "appearance", "negative")


def previous(root):
    blob = (root / "occlusion.json").read_bytes()
    if digest(blob) != BOUND:
        raise ValueError("require the frozen nominal occlusion analysis")
    return parse(blob)


def release(row, part, models):
    item = base.scene(part, row["index"], False)
    plan, choice, views = base.O.approach(item, models)
    read = row["measurements"][base.RAW]
    if (
        asdict(item) != row["scene"]
        or not choice
        or canonical(plan) != canonical(row["plan"])
        or not read
        or not read["truth"]
        or not read["truth"]["settled"]
    ):
        raise ValueError("expected the original settled command")
    run = base.I.launch(item, choice.release)
    obs = base.prior.T.follow(run, item.seed)
    if (
        digest(canonical(run.result)) != read["transfer"]
        or digest(canonical(run.witness)) != read["witness"]
        or obs.timestamps() != read["timestamps"]
        or base.I.labels(run, obs, plan["marker_mm"]) != read["truth"]
    ):
        raise ValueError("transfer changed")
    return item, run.sim, obs.window[-1][1], views[0]["cameras"]


def snapshots(root):
    old = previous(root)
    models = base.O.E.Readers.load()
    profile = base.A.Profile.issued()
    _, signature = base.layouts()
    for part in PARTS:
        rows, key = base.load(root, part, models, False, profile, signature)
        group = old["groups"][part]
        if key != old["archives"][part] or len(rows) != group["starts"]:
            raise ValueError("unrecognized source archive")
        indices = [
            r["index"]
            for r in rows
            if r["measurements"][base.RAW]
            and (r["measurements"][base.RAW]["truth"] or {}).get("settled")
            and r["hidden"]["native"]
        ]
        if indices != [r["index"] for r in group["records"]]:
            raise ValueError("different missing marks")
        for case in group["records"]:
            row = rows[case["index"]]
            item, sim, state, cameras = release(row, part, models)
            yield part, case, row, item, sim, state, cameras


def center(camera):
    *_, rig = geometry(camera)
    return (-1000 * rig.rotation.T @ rig.translation).tolist()


def describe(part, case, row, item, sim, state, cameras):
    marks = base.fixture.locations(item.seed, "nominal", base.P.NATIVE)
    boxes = []
    for i in sorted((*sim.parts, *sim.obstacles)):
        boxes.append(
            dict(
                name=sim.model.geom(i).name,
                center=(1000 * (state.geom_xpos[i] - base.I.ORIGIN)).tolist(),
                axes=state.geom_xmat[i].reshape(3, 3).tolist(),
                half=(1000 * sim.model.geom_size[i]).tolist(),
            )
        )
    tests = []
    for previous, entry in zip(
        case["measurements"], row["hidden"]["native"], strict=True
    ):
        eye = entry["eye"]
        code = entry["code"]
        if occlusion.bound(entry, sim, state, cameras[eye], marks) != previous:
            raise ValueError("old certificate changed")
        tests.append(
            dict(
                eye=eye,
                code=code,
                corners=marks[code].tolist(),
                camera=center(cameras[eye]),
                cells=previous["cells"],
                original=previous["bounds"],
            )
        )
    request = row["additional"]["request"]
    if not np.isclose(np.linalg.norm(request["shift_mm"]), 50, rtol=0, atol=1e-8):
        raise ValueError("unexpected displacement")
    return dict(
        part=part,
        index=row["index"],
        transfer=row["measurements"][base.RAW]["transfer"],
        request=request,
        boxes=boxes,
        tests=tests,
    )


def build(root):
    items = []
    for args in snapshots(root):
        scene = describe(*args)
        items.append(scene)
        print(scene["part"], scene["index"], len(scene["tests"]), flush=True)
    return dict(**SCOPE, format="table-shadow-1", bound=BOUND, items=items)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    result = build(a.root)
    print(len(result["items"]), sum(len(z["tests"]) for z in result["items"]))
    print(reader.save(a.output, canonical(result) + b"\n", a.verify))


if __name__ == "__main__":
    main()
