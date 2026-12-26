"""Apply frozen geometry and probability vetoes, then evaluate complete starts."""

from __future__ import annotations
import numpy as np
from contact_study import screen
from .. import assessment as a, corpus
from ..augmentation import contrast
from . import replay, cases

PAIRS = (
    ("mixture", "no_wheels"),
    ("mixture", "fixed"),
    ("neural", "population"),
    ("neural", "optical"),
    ("optical", "population"),
    ("mixture", "measured"),
    ("neural", "mixture"),
)


def calibrate(dataset):
    if dataset.panel != "calibration" or len(dataset) != corpus.COUNTS["calibration"]:
        raise ValueError("reserved calibration required")
    thresholds = {}
    for name, data in dataset.tape.items():
        pred = dataset.prediction(name)
        thresholds[name] = dict(
            risk=vars(
                screen.calibrate(pred.probability, data["support"], dataset.hit, 1)
            ),
            geometry=vars(
                screen.calibrate(data["strip"], data["support"], dataset.hit, 1)
            ),
            radius=a.radius_level(pred, dataset.actual),
        )
    return thresholds


def validate(levels):
    n = corpus.COUNTS["calibration"]
    if set(levels) != set(replay.METHODS):
        raise ValueError("missing calibration")
    counts = set()
    for x in levels.values():
        for k in ("geometry", "risk"):
            t = screen.Threshold(**x[k])
            if t.percent != 1 or t.positive_groups > n:
                raise ValueError("wrong cutoff")
            counts.add(t.positive_groups)
        level = x["radius"]
        if (
            level["n"] != n
            or level["rank"] != int(np.ceil(0.9 * (n + 1)))
            or level["relative"] is not False
            or not np.isfinite(level["q"])
            or level["q"] < 0
        ):
            raise ValueError("wrong confidence radius")
    if len(counts) != 1:
        raise ValueError("calibration cohorts differ")
    return levels


def summarize(values, moving):
    return {
        k: a.stats(values[v])
        for k, v in (("all", slice(None)), ("excited", moving), ("rest", ~moving))
    }


def evidence(dataset, name, levels):
    data = dataset.tape[name]
    pred = dataset.prediction(name)
    actual, hit = dataset.actual, dataset.hit
    labels = contrast.errors(pred, actual, hit)
    metrics = dict(
        accuracy=a.accuracy(pred, actual, hit),
        by_motion=summarize(labels["endpoint_m"], dataset.moving),
        status={
            s: int(np.sum(data["status"] == i)) for i, s in enumerate(cases.STATUS)
        },
    )
    if name not in cases.REFERENCES:
        delta = abs(dataset.measured - data["rates"])
        metrics["history"] = dict(
            wheel_mps=summarize(delta[:, :, 1:], dataset.moving),
            yaw_rad_s=summarize(delta[:, :, 0], dataset.moving),
            offset_abs=a.stats(abs(data["estimated_offset"])),
            noise=a.stats(data["estimated_noise"]),
        )
    ranks = pred.ranks()["endpoint"]
    masks = dict(support=data["support"])
    metrics["supported"], original = a.choices(ranks, masks["support"], actual, hit)
    if levels is None:
        events = original
    else:
        masks = replay.compose(
            name, pred, data["strip"], data["support"], data.get("rigid"), levels
        )
        metrics["guarded"], events = a.choices(ranks, masks["admitted"], actual, hit)
        metrics["intervals"], _ = a.intervals(pred, actual, levels[name]["radius"])
        metrics["extra_rigid_veto"] = int(
            (masks["path"] & masks["risk"] & ~masks["rigid"]).sum()
        )
    for k in ("useful", "terminal", "held", "strike"):
        labels[k] = events[k][:, 0]
    labels["leak"] = events["leak"]
    return metrics, labels, dict(**masks, selected=events["selected"])


def measure(dataset, levels=None):
    if (levels is None) != (dataset.panel == "dev"):
        raise ValueError("only development omits the vetoes")
    if levels is not None:
        validate(levels)
    models, per_start, events = {}, {}, {}
    for name in replay.METHODS:
        metrics, labels, masks = evidence(dataset, name, levels)
        models[name] = metrics
        per_start[name] = labels
        events.update({name + "." + k: v for k, v in masks.items()})
    block = dataset.panel == "wrong_view"
    paired = per_start
    if block:
        # Sharing the same camera observations couples each original shard.
        paired = {
            name: {k: x.reshape(-1, corpus.SHARD).mean(-1) for k, x in z.items()}
            for name, z in per_start.items()
        }
    matches = contrast.paired(paired, PAIRS)
    scores = {name + "." + k: v for name, z in per_start.items() for k, v in z.items()}
    scores["moving"] = dataset.moving
    return (
        dict(
            groups=len(dataset),
            excited=int(dataset.moving.sum()),
            resampling="shard" if block else "start",
            models=models,
            paired=matches,
        ),
        events,
        scores,
    )
