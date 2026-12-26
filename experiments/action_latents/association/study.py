"""Seal cutoffs on aligned starts before asking about camera substitutions."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
from rover_replay.records import canonical, digest, parse
from . import detector, features, histories, motion, train
from .. import corpus, evaluation

PARTS = ("test", "geometry", "lag_grip")
LOCKS = Path(__file__).resolve().parents[1] / "locks"


def selection(model, primary, video, identity):
    navigation = evaluation.Selection.read(LOCKS, primary, video)
    if (LOCKS / "association.json").read_bytes() != (
        model / "association.json"
    ).read_bytes():
        raise ValueError("unregistered association model")
    models, info = train.read(model, identity)
    combined = digest(
        canonical(
            dict(
                navigation=navigation.digest,
                association=identity,
                study=digest(Path(__file__).read_bytes()),
            )
        )
    )
    return combined, models, info


def inspect_all(data, method, donor, model):
    if method not in histories.SENSORS:
        raise ValueError("rate contract")
    wheels = method == "full"
    source = data.donor(donor)
    # When encoders aren't available, remove them before scoring. Only the
    # controlled assignment above can use the original donor's motion trace.
    if not wheels:
        steps = data.motion.copy()
        steps[..., 0] = 0
        data = replace(data, motion=steps)
    valid = data.supported[source]
    active = motion.informative(data.motion, wheels)
    x = histories.aligned(data, source, wheels)
    return source, active, valid, detector.scores(x, model)


def calibrate(root, models, info, combined, out, verify):
    data = histories.load(root, "calibration")
    if not data.supported.all() or data.signature in (info["fit"], info["dev"]):
        raise ValueError("calibrate on complete separate histories")
    levels = {}
    scores = {}
    for sensor, model in models.items():
        _, moving, _, values = inspect_all(data, sensor, "clean", model)
        scores[sensor + ".moving"] = moving
        levels[sensor] = dict(
            method=info["runs"][sensor]["method"],
            wheels=sensor == "full",
            levels={name: detector.threshold(z) for name, z in values.items()},
        )
        scores.update({sensor + "." + key: value for key, value in values.items()})
    blob = corpus.encode(scores)
    doc = canonical(
        dict(
            version="motion-cutoffs-1",
            selection=combined,
            levels=levels,
            source=data.signature,
            scores=digest(blob),
        )
    )
    corpus.write_once(out / "scores.npz", blob, verify)
    corpus.write_once(out / "thresholds.json", doc, verify)
    return digest(doc)


def read(path, sha, combined, info):
    raw = path.read_bytes()
    d = parse(raw)
    if (
        digest(raw) != sha
        or canonical(d) != raw
        or d["version"] != "motion-cutoffs-1"
        or d["selection"] != combined
        or d["source"] in (info["fit"], info["dev"])
        or set(d["levels"]) != set(histories.SENSORS)
    ):
        raise ValueError("incorrect association cutoffs")
    for k, record in d["levels"].items():
        if (
            record["wheels"] is not (k == "full")
            or record["method"] != info["runs"][k]["method"]
            or set(record["levels"]) != set(features.NAMES)
            or any(
                t["n"] != corpus.COUNTS["calibration"]
                for t in record["levels"].values()
            )
        ):
            raise ValueError("incomplete association thresholds")
    return d


def ranges(series, denominator=None, *, draws=4000):
    """Common draws over intact shards, including alternative camera assignments."""
    a = np.asarray(series)
    if (
        a.ndim != 1
        or not len(a)
        or len(a) % corpus.SHARD
        or a.dtype.kind not in "biuf"
        or not np.isfinite(a).all()
        or type(draws) is not int
        or draws <= 0
    ):
        raise ValueError("incomplete shard evidence")
    eligible = np.ones(len(a), bool) if denominator is None else denominator
    if eligible.dtype != np.bool_ or eligible.shape != a.shape or not eligible.any():
        raise ValueError("empty sampling frame")
    width = corpus.SHARD
    counts = eligible.reshape(-1, width).sum(1)
    total = (a * eligible).reshape(-1, width).sum(1, dtype=float)
    idx = np.random.default_rng(444821).integers(len(counts), size=(draws, len(counts)))
    n = counts[idx].sum(1)
    keep = n > 0
    results = total[idx].sum(1)[keep] / n[keep]
    lo, hi = np.quantile(results, [0.025, 0.975])
    return dict(
        n=int(eligible.sum()),
        total=float(total.sum()),
        rate=float(total.sum() / eligible.sum()),
        lo=float(lo),
        hi=float(hi),
        draws=int(keep.sum()),
    )


def summarize(valid, active, values, record):
    if set(values) != set(features.NAMES) or record["method"] not in values:
        raise ValueError("wrong score family")
    result, trace = {}, dict(supported=valid, active=active)
    for name, z in values.items():
        reject = detector.alarm(z, valid, record["levels"][name])
        trace[name + ".score"] = z
        trace[name + ".alarm"] = reject
        result[name] = dict(
            total=ranges(reject),
            moving=ranges(reject, active) if active.any() else None,
            quiet=ranges(reject, ~active) if (~active).any() else None,
        )
    trace["veto"] = trace[record["method"] + ".alarm"]
    trace["strict"] = trace["veto"] | ~active
    comparisons = {}
    for name in ("peak", "gap"):
        change = trace["contrastive.alarm"].astype(int) - trace[name + ".alarm"]
        comparisons["contrastive-" + name] = ranges(change)
    return dict(
        method=record["method"],
        methods=result,
        strict=ranges(trace["strict"]),
        differences=comparisons,
        unsupported=int((~valid).sum()),
    ), trace


def assess(root, models, info, calib, calibration, out, part, verify):
    if part not in PARTS:
        raise ValueError("reserved part required")
    series = histories.load(root, part)
    if series.signature in (info["fit"], info["dev"], calib["source"]):
        raise ValueError("evaluation overlap")
    report, records = {}, {}
    extra = histories.EXTRA if part == "test" else ()
    for name in (*histories.STANDARD, *extra):
        data = series
        donor = name
        if name in extra:
            donor = "clean"
            if name == "gyro_bias":
                # Exactly reproduce the raw float32 intervention before rate integration.
                data = histories.load(root, part, change=name)
                if not np.array_equal(data.vision, series.vision):
                    raise ValueError("gyro control changed images")
            else:
                data = histories.load(root, part, change=name)
                if not np.array_equal(data.motion, series.motion):
                    raise ValueError("camera control changed rates")
            if data.signature != series.signature:
                raise ValueError("inconsistent source")
        report[name] = {}
        for key, model in models.items():
            src, active, valid, values = inspect_all(data, key, donor, model)
            if name in ("masked", "blank") and valid.any():
                raise ValueError("missing support")
            summary, trace = summarize(valid, active, values, calib["levels"][key])
            report[name][key] = summary
            for label, value in dict(trace, source=src).items():
                records[f"{name}.{key}.{label}"] = value
            print(
                part,
                name,
                key,
                summary["method"],
                int(trace["veto"].sum()),
                len(data),
                flush=True,
            )
    raw = corpus.encode(records)
    doc = canonical(
        dict(
            version="association-evaluation-1",
            part=part,
            source=series.signature,
            selection=calib["selection"],
            thresholds=calibration,
            n=len(series),
            scores=digest(raw),
            analysis=report,
        )
    )
    corpus.write_once(out / "scores.npz", raw, verify)
    corpus.write_once(out / "summary.json", doc, verify)
    return digest(doc)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "model", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("stage", choices=("calibration", "test"))
    p.add_argument("--primary", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--association", required=True)
    p.add_argument("--cutoffs")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    cv.setNumThreads(1)
    combined, models, info = selection(
        args.model, args.primary, args.video, args.association
    )
    folder = args.out / "calibration"
    if args.stage == "calibration":
        if args.cutoffs:
            p.error("separate calibration fit required")
        key = calibrate(args.root, models, info, combined, folder, args.verify)
        print("calibration", key, flush=True)
        return
    if not args.cutoffs:
        p.error("calibration identity required")
    criteria = read(folder / "thresholds.json", args.cutoffs, combined, info)
    for panel in PARTS:
        key = assess(
            args.root,
            models,
            info,
            criteria,
            args.cutoffs,
            args.out / panel,
            panel,
            args.verify,
        )
        print(panel, key, flush=True)


if __name__ == "__main__":
    main()
