"""Robust mounting comparison with independent training, calibration and test fixtures."""

from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import cv2
import numpy as np
from rover_replay.records import canonical, digest, parse
from visual_motion import scene, evaluate
from . import rig_check as check, rig_run as first, consensus as C


STAGES = {"fit": 4096, "calibration": 1024, "test": 2048}
METHODS = ("sgbm", "tiled", "vote", "whitened")


def sample(i, stage):
    items = {}
    for tag, image, up, actual, vertical in first.views(i, calibration=stage != "test"):
        measures = {"vote": asdict(C.vote(image, up))}
        if stage != "fit":
            for method in ("sgbm", "tiled"):
                measures[method] = asdict(check.observe(image, up, method))
        part = dict(
            source=scene.identify([image.left, image.right, up]), measurements=measures
        )
        if stage == "test":
            part.update(actual=actual.tolist(), vertical=vertical)
        items[tag] = part
    return dict(index=i, views=items)


def indices(stage):
    start = STAGES[stage]
    return range(start, start + first.COUNT)


def capture(stage):
    rows = []
    for i in indices(stage):
        rows.append(sample(i, stage))
        if len(rows) % 8 == 0:
            print(stage, len(rows), flush=True)
    return rows


def fit(rows):
    return C.Metric.fit(
        [
            check.Result(**row["views"][s + "/normal"]["measurements"]["vote"])
            for row in rows
            for s in first.SURFACE
        ]
    )


def score(metric, view, key):
    if key not in METHODS:
        raise ValueError("unknown stationary diagnostic")
    if key == "whitened":
        return metric.score(check.Result(**view["measurements"]["vote"]))
    return view["measurements"][key]["score_px"]


def calibrate(metric, rows):
    cuts = {}
    for k in METHODS:
        pairs = [
            [score(metric, row["views"][s + "/normal"], k) for s in first.SURFACE]
            for row in rows
        ]
        cuts[k] = first.threshold([max(p) for p in pairs if None not in p])
    return cuts


def counts(metric, values, method, cut):
    tags = []
    warnings = []
    scores = []
    for v in values:
        value = score(metric, v, method)
        alert = value is not None and value > cut
        warnings.append(alert)
        if value is not None:
            scores.append(value)
        tags.append(
            "unknown" if value is None else "warning" if alert else "consistent"
        )
    result = {k: tags.count(k) for k in ("consistent", "warning", "unknown")}
    result["score"] = evaluate.stats(np.asarray(scores)) if scores else None
    if method != "whitened":
        observations = [x["measurements"][method] for x in values]
        result["reasons"] = dict(
            Counter(x["reason"] for x in observations if x["reason"])
        )
        e = [
            check.rms(np.subtract(x["plane"], v["actual"]))
            for x, v in zip(observations, values)
            if x["plane"] is not None
        ]
        result["plane_rms_px"] = evaluate.stats(np.asarray(e)) if e else None
    return result, np.asarray(warnings, float)


def report(metric, limits, rows):
    groups = [f"{s}/{k}" for s in first.SURFACE for k in first.CASES] + ["blank/normal"]
    if not rows or any(set(x["views"]) != set(groups) for x in rows):
        raise ValueError("incomplete test conditions")
    details = {}
    votes = {}
    for group in groups:
        views = [x["views"][group] for x in rows]
        details[group] = {}
        for key in METHODS:
            one, v = counts(metric, views, key, limits[key]["limit_px"])
            details[group][key] = one
            votes[group, key] = v

    def compare(parts):
        freq = {k: np.mean([votes[tag, k] for tag in parts], axis=0) for k in METHODS}
        return dict(
            fraction={k: float(x.mean()) for k, x in freq.items()},
            vote_minus_tiled=evaluate.paired(freq["vote"], freq["tiled"]),
            vote_minus_sgbm=evaluate.paired(freq["vote"], freq["sgbm"]),
            whitened_minus_sgbm=evaluate.paired(freq["whitened"], freq["sgbm"]),
            whitened_minus_vote=evaluate.paired(freq["whitened"], freq["vote"]),
        )

    return dict(
        cases=details,
        primary=compare(first.PRIMARY),
        unchanged=compare([s + "/normal" for s in first.SURFACE]),
    )


def recipe():
    return dict(
        original=first.recipe(),
        starts=STAGES,
        algorithm=digest(Path(C.__file__).read_bytes()),
        runner=digest(Path(__file__).read_bytes()),
    )


def read(root, stage):
    raw = (root / (stage + ".json")).read_bytes()
    d = parse(raw)
    if (
        d["recipe"] != recipe()
        or d["stage"] != stage
        or [x["index"] for x in d["rows"]] != list(indices(stage))
        or raw != canonical(d) + b"\n"
    ):
        raise ValueError("invalid evidence")
    return d, digest(raw)


def distinct(*collections):
    seen = set()
    for collection in collections:
        ids = {z["source"] for row in collection for z in row["views"].values()}
        if ids & seen:
            raise ValueError("reused camera evidence")
        seen.update(ids)


def execute(root, stage, verify):
    doc = dict(recipe=recipe(), stage=stage)
    if stage == "fit":
        rows = capture(stage)
        doc.update(metric=fit(rows).data())
    else:
        training, key = read(root, "fit")
        metric = fit(training["rows"])
        if metric.data() != training["metric"]:
            raise ValueError("different ordinary fit")
        doc["fit"] = key
        if stage == "calibration":
            rows = capture(stage)
            distinct(training["rows"], rows)
            doc["limits"] = calibrate(metric, rows)
        else:
            normal, identity = read(root, "calibration")
            limits = calibrate(metric, normal["rows"])
            if key != normal["fit"] or limits != normal["limits"]:
                raise ValueError("changed diagnostic thresholds")
            doc["calibration"] = identity
            rows = capture(stage)
            distinct(training["rows"], normal["rows"], rows)
    data = first.publish(root / (stage + ".json"), dict(**doc, rows=rows), verify)
    if stage == "test":
        metrics = report(metric, limits, rows)
        first.publish(
            root / "results.json", dict(evidence=data, limits=limits, **metrics), verify
        )
        print(metrics["primary"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stages", nargs="+", choices=STAGES)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    for stage in a.stages:
        execute(a.root, stage, a.verify)


if __name__ == "__main__":
    main()
