"""Consolidate the whole-drive results and both paired timing passes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from keyframe_motion import cohort
from rover_replay.records import canonical, digest, parse
from . import audit, comparison, evaluate, fusion, glare, matched, timing


def read(path, tag):
    raw = path.read_bytes()
    value = parse(raw)
    if (
        raw != canonical(value) + b"\n"
        or value["format"] != "precision-" + tag + "-1"
        or value["scope"] != "synthetic"
        or type(value["pilot"]) is not bool
    ):
        raise ValueError("invalid " + tag + " receipt")
    return value, digest(raw)


def paired(pass_a, pass_b, positions, count, pilot):
    if not all(
        pass_a[k] == pass_b[k] for k in ("parallel", "python", "machine", "numpy")
    ):
        raise ValueError("inconsistent timing environment")
    results = []
    for i, data in enumerate((pass_a, pass_b)):
        expected = [timing.order(j, bool(i))[0] for j in range(count)]
        rows = data["ns"]
        if (
            data["pilot"] is not pilot
            or data["positions"] != positions
            or data["reversed"] is not bool(i)
            or data["first"] != expected
            or len(rows) != count
            or data["parallel"]["reported"] != 1
            or any(set(row) != set(timing.earlier.METHODS) for row in rows)
            or any(
                type(ns) is not int or ns <= 0
                for row in rows
                for samples in row.values()
                for _, ns in samples
            )
        ):
            raise ValueError("invalid paired timing")
        actual = timing.summarize(rows)
        if actual != data["summary"]:
            raise ValueError("different timing summary")
        results.append(actual)
    return results


def verify_drives(index, records, glare):
    keep = {
        k: matched.sample(k, records["pilot"], glare=glare) for k in matched.panels.TEST
    }
    expected = [i for i, row in enumerate(index) if row["index"] in keep[row["part"]]]
    actual = records["rows"]
    if [v["index"] for v in actual] != expected or any(
        index[i]["motion"] != row["motion"]
        for i, row in zip(expected, actual, strict=True)
    ):
        raise ValueError("different matched drives")
    if glare:
        if any(
            row["before"]["pixels"] != row["after"]["pixels"]
            or row["before"]["digest"] == row["after"]["digest"]
            or row["physics"] != index[row["index"]]["physics"]
            for row in actual
        ):
            raise ValueError("unchanged glare or modified physics")
    elif any(
        set(row["checks"]) != set(timing.earlier.METHODS)
        or any(not 0 <= v["worst"] <= 1e-5 for v in row["checks"].values())
        for row in actual
    ):
        raise ValueError("unverified timed position")


def consolidate(scores, streams, stress, timed, first, second):
    doc, key = read(scores / "report.json", "evaluation")
    pilot, name = doc["pilot"], doc["selected"]
    _, _, index, source = evaluate.read(scores, pilot, name, doc["selection"])
    expected = [p.key for p in fusion.rules()] + list(fusion.LEARNED)
    if (
        doc["methods"] != ["prior", "keyframe", "stereo", "targeted", *expected]
        or name not in expected
        or len(index) != (90 if pilot else 6144)
    ):
        raise ValueError("incomplete reader comparison")
    with source:
        truth = source["truth"]
        errors = np.stack(
            [
                np.linalg.norm(source["pose_" + k][..., :2] - truth[..., :2], axis=-1)
                for k in doc["methods"]
            ],
            axis=-1,
        )
        radii = {k: source["radius_" + k] for k in comparison.radius.METHODS}
        groups = evaluate.dataset.groups(index, "test")
        summary = comparison.summarize(errors, doc["methods"], name, groups, radii)
        if summary != doc["results"]:
            raise ValueError("different error summary")
    checks = {}
    peaks = []
    for method in expected:
        record, check = read(streams / (method + ".json"), "stream")
        entry = record["agreement"]
        if (
            record["result"] != key
            or record["pilot"] is not pilot
            or record["driver"] != digest(Path(audit.__file__).read_bytes())
            or record["method"] != method
            or entry["steps"] != len(index) * 50
            or sum(entry["reasons"].values()) != entry["steps"]
            or any(not 0 <= v <= 1e-9 for v in entry["maximum"].values())
        ):
            raise ValueError("incomplete streaming check")
        checks[method] = check
        peaks.append(entry["maximum"]["pose"])
    diagnostic, glare_key = read(stress / "glare.json", "glare")
    trace, timed_key = read(timed, "timed")
    if (
        diagnostic["predictions"] != digest((stress / "glare.npz").read_bytes())
        or diagnostic["driver"] != digest(Path(glare.__file__).read_bytes())
        or trace["driver"] != digest(Path(timing.__file__).read_bytes())
        or any(
            rec["score"] != key or rec["pilot"] is not pilot
            for rec in (trace, diagnostic)
        )
    ):
        raise ValueError("inconsistent stress or timing results")
    verify_drives(index, trace, False)
    verify_drives(index, diagnostic, True)
    a, a_key = read(first, "latency")
    b, b_key = read(second, "latency")
    costs = paired(a, b, timed_key, len(trace["rows"]), pilot)
    performance = all(x["lower"] for x in costs)
    return dict(
        format="precision-verdict-1",
        scope="synthetic",
        pilot=pilot,
        selected=name,
        score=key,
        selection=doc["selection"],
        streams=checks,
        motion_steps=len(index) * len(checks) * 50,
        peak_pose=max(peaks),
        diagnostic=glare_key,
        timed=timed_key,
        latency=[a_key, b_key],
        decision=doc["decision"],
        timing_pass=performance,
        speed_ratios=[x["median_ratio"] for x in costs],
        advance_to_controller_experiment=(
            not pilot and performance and doc["decision"]["accuracy_pass"]
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("scores", "streams", "stress", "timed", "first", "second", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    record = consolidate(a.scores, a.streams, a.stress, a.timed, a.first, a.second)
    print(cohort.store(a.out, record, a.verify))


if __name__ == "__main__":
    main()
