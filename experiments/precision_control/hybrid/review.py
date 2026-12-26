"""Replay the preselected original and braking outcomes without a server."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from rover_dynamics.scores import wrapped
from rover_replay.records import canonical, digest, parse, seal
from study_io import opencv

from .. import review as base
from . import archive, belief, drive, ledger, score
from .drive import ARMS, S


def motion(x, z):
    """Separate requested, retrospectively measured and estimated body speed."""
    path = x["poses"][:: S.BLOCK]
    mid = path[:-1, 2] + 0.5 * wrapped(np.diff(path[:, 2]))
    delta = np.diff(path[:, :2], axis=0)
    true = (np.cos(mid) * delta[:, 0] + np.sin(mid) * delta[:, 1]) / 0.1
    requests = x["commands"].reshape(82, 5, 2).mean((1, 2))

    def series(v):
        return [None, *base.series(v)]

    return dict(
        request=series(requests),
        actual=series(true),
        estimate=series(x["motion"][:, 0]),
        prior=series(x["native"][:, 0]),
        forecast="0" + base.channel(x["forecast"]),
        code=z["return_code"],
        jump=z["shift_m"],
        changed_ms=z["changed_ms"],
        slowing=z["speed_drop_mps"],
        request_drop=z["request_drop_mps"],
    )


def example(repo, bank, source, item, full):
    part = item["part"]
    index = item["index"]
    if (
        repo.recipe["part"] != part
        or len(item["roles"]) == 0
        or part not in ("combined", "repeat", "braking")
    ):
        raise ValueError("different outage example")
    row, x = next(repo.read(index=index))
    labels, _, _ = score.trial(repo.recipe, bank, row, x)
    if len(row["lost"]) != 8:
        raise ValueError("expected an eight-frame loss")
    c, *_ = drive.scenario(repo.recipe["seed"], part, row["source"], bank)
    scene = dict(
        study="hybrid",
        part=part,
        index=index,
        roles=item["roles"],
        seed=repo.recipe["seed"],
        source=source,
        scope="synthetic",
        lost=row["lost"],
        period_ms=100,
        terrain=[asdict(p) for p in c.ground.patches],
        plan=base.series(x["intended"][0, :: S.BLOCK]),
    )
    tracks = []
    raw = []
    fixture = None
    for i, arm in enumerate(ARMS[:2]):
        trace = {k: v[i] for k, v in x.items()}
        if arm == "hybrid":
            scene["inference"] = belief.explain(
                row["lost"][0],
                trace["supported"],
                trace["commands"],
                trace["native"],
                trace["forecast"],
                trace["motion"],
            )
        summary = base.track(arm, trace, labels[arm])
        summary["motion"] = motion(trace, labels[arm])
        tracks.append(summary)
        if full:
            body, entry = base.articulated(c, row, trace, summary)
            if fixture is not None and fixture != body:
                raise ValueError("different articulated fixtures")
            fixture = body
            raw.append(entry)
    compact = dict(scene, format="precision-control-review-1", runs=tracks)
    if full:
        return compact, dict(
            scene,
            format="precision-control-poses-1",
            link_period_ms=20,
            fixture=fixture,
            runs=raw,
        )
    return compact, None


def overview(doc):
    group = doc["pooled"]
    return dict(
        n=group["requests"],
        starts=group["started"],
        advance=doc["decision"]["followup_simulation_only"],
        interval=doc["decision"]["primary"]["interval95"],
        arms=[
            dict(
                id=arm,
                **{
                    k: group["arms"][arm][k]
                    for k in ("success", "strike", "held_after_start", "unsettled")
                },
            )
            for arm in ARMS
        ],
    )


def release(root, evidence, out, *, pilot=False, verify=False, full=False):
    opencv.serial()
    cv2.setRNGSeed(30)
    bank = S.setup(True)
    key = ledger.verify(evidence, pilot)
    doc = parse((evidence / ledger.L.JSON).read_bytes())
    examples = []
    hashes = {}

    def put(name, content):
        if verify:
            if (out / name).read_bytes() != content:
                raise ValueError("changed paired replay " + name)
        else:
            seal(out / name, content)
        hashes[name] = digest(content)

    for item in doc["examples"]:
        repo = archive.source(root, item["part"], bank, pilot)
        source = repo.inventory()[1]
        if doc["origin"]["manifests"][item["part"]] != source:
            raise ValueError("different motion histories")
        scene, links = example(repo, bank, source, item, full)
        examples.append(scene)
        if full:
            put(f"{item['part']}-{item['index']:03}.json", canonical(links) + b"\n")
    if not examples:
        raise ValueError("no registered paired examples")
    payload = dict(
        scope="synthetic",
        source=key,
        pilot=pilot,
        study="hybrid",
        cases=examples,
        overview=overview(doc),
    )
    put("review.html", base.page(payload))
    if full:
        put("tracks.json", canonical(payload) + b"\n")
    return hashes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "evidence", "out"):
        p.add_argument(name, type=Path)
    for name in ("pilot", "verify", "full"):
        p.add_argument("--" + name, action="store_true")
    print(release(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
