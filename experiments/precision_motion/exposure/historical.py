"""Replay the earlier glare sample as a development diagnostic only."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import cv2
import numpy as np
from keyframe_motion import cases, cohort
from rover_replay.records import digest
from study_io import opencv
from visual_motion import scene

from .. import evaluate, glare, matched, panels, profile, verdict
from . import optics, scenes, score, tracker

HISTORICAL = ("targeted", "keyframe", "stacked")


def reconstruct(item, info):
    """Regenerate and check a complete earlier run before withholding all odd slots."""
    case = (
        scene.draw(panels.SEEDS[-1], "test", item["draw"])
        if item["group"] == "ordinary"
        else cases.new_motion(item["seed"], item["draw"], "normal")
    )
    if (
        item["appearance"] != "normal"
        or case.seed != item["seed"]
        or item["group"] != info["group"]
    ):
        raise ValueError("wrong diagnostic case")
    signals, trace = scene.acquire(case)
    matched.previous.check(signals, trace, dict(item, full=info["before"]["digest"]))
    normal = signals.frames
    exposed = tuple(glare.saturate(pair, i) for i, pair in enumerate(normal))
    if glare.stamps(normal) != info["before"] or glare.stamps(exposed) != info["after"]:
        raise ValueError("different diagnostic replay")

    def keep(pairs):
        return scenes.Input(
            signals.start_up,
            signals.command,
            signals.gyro,
            tuple(None if i % 2 else p for i, p in enumerate(pairs)),
        )

    return keep(normal), keep(exposed)


def trajectory(data, release):
    reader = tracker.Tracker(release, data.up, data.frames[0])
    return np.stack([reader.update(*block).pose for block in data.blocks()])


def historical(scores, stress):
    record, receipt = verdict.read(stress / "glare.json", "glare")
    key, _, items, saved = evaluate.read(scores, False, "stacked", profile.SELECTION)
    raw = (stress / "glare.npz").read_bytes()
    with saved, np.load(io.BytesIO(raw), allow_pickle=False) as replay:
        if (
            record["pilot"] is not False
            or tuple(record["methods"]) != HISTORICAL
            or record["score"] != key
            or record["selection"] != profile.SELECTION
            or record["calibration"] != profile.CALIBRATION
            or record["driver"] != digest(Path(glare.__file__).read_bytes())
            or record["predictions"] != digest(raw)
        ):
            raise ValueError("wrong earlier glare release")
        verdict.verify_drives(items, record, True)
        rows = record["rows"]
        indices = replay["indices"]
        if indices.tolist() != [r["index"] for r in rows]:
            raise ValueError("wrong diagnostic order")
        groups = {
            g: np.flatnonzero([r["group"] == g for r in rows]) for g in scenes.GROUPS
        }
        if (
            tuple(map(len, groups.values())) != (96, 96, 192)
            or len({r["physics"] for r in rows}) != 384
        ):
            raise ValueError("incomplete historical sample")
        truth = saved["truth"][indices, None, :, :2]
        normal = np.stack(
            [saved["pose_" + method][indices] for method in HISTORICAL], axis=1
        )
        prior = {
            name: np.linalg.norm(x[..., :2] - truth, axis=-1)
            for name, x in (("normal", normal), ("glare", replay["positions"]))
        }
        old = glare.summarize(
            groups,
            list(HISTORICAL),
            prior["normal"],
            prior["glare"],
            dict(normal=saved["radius_recurrent"][indices], glare=replay["radii"]),
        )
        if old != record["summaries"]:
            raise ValueError("changed original glare errors")
    return (
        receipt,
        [(items[j], r) for j, r in zip(indices, rows, strict=True)],
        groups,
        truth,
        prior,
    )


def run(scores, stress, out, *, verify=False, progress=None):
    opencv.serial()
    cv2.setRNGSeed(30)
    release = profile.load()
    receipt, items, groups, truth, prior = historical(scores, stress)
    tracks = []
    for i, (item, info) in enumerate(items):
        pair = reconstruct(item, info)
        tracks.append(np.stack([trajectory(data, release) for data in pair]))
        if progress and (i + 1) % 16 == 0:
            progress(i + 1)
    values = np.stack(tracks)
    errors = np.linalg.norm(values[..., :2] - truth, axis=-1)
    summary = {}
    for group, ids in groups.items():
        summary[group] = {"motions": len(ids)}
        for j, name in enumerate(("normal", "glare")):
            summary[group][name] = {
                method: score.endpoint(prior[name][ids, i])
                for i, method in enumerate(HISTORICAL)
            } | dict(adaptive=score.endpoint(errors[ids, j]))
    document = dict(
        format="exposure-historical-1",
        scope="synthetic",
        role="development-diagnostic",
        previous=receipt,
        pose=profile.POSE,
        driver=digest(Path(__file__).read_bytes()),
        modules=cohort.software(optics, tracker, scenes, score),
        parallel=opencv.verify(),
        poses=scene.identify([values]),
        summary=summary,
    )
    return cohort.store(out, document, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("scores", "stress", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda n: print(n, flush=True)))


if __name__ == "__main__":
    main()
