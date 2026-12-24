"""Compare immutable position histories with the complement of the anchor slots."""

from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
import io
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse
from ..window import capture
from . import alignment as A, present, trials as T

WEIGHTS = {"primary": 2, "noisy": 2, "outage": 2, "outlier": 1, "bias": 1, "expired": 1}


def reference(raw, doc, key):
    ref = parse(raw)
    supplied = doc["given"]["indices"]
    expected = sorted(set(range(1, len(doc["times"]))) - set(supplied))
    labels = ref["values"]
    if (
        ref["format"] != "withheld-camera-positions-1"
        or ref["scope"] != doc["scope"]
        or ref["input"] != key
        or ref["route"] != doc["route"]
        or labels["indices"] != expected
        or not expected
        or expected[-1] != doc["available"] - 1
        or np.shape(labels["xy"]) != (len(expected), 2)
    ):
        raise ValueError("overlapping anchor and scoring points")
    points = np.asarray(labels["xy"], float)
    if not np.isfinite(points).all():
        raise ValueError("non-finite reference")
    return np.array(expected), points


def load(folder, doc, key, pilot):
    raw = (folder / "decisions.json").read_bytes()
    saved = parse(raw)
    positions = (folder / "positions.npy").read_bytes()
    cases = T.cases(doc["route"], pilot)
    rows = saved["rows"]
    if (
        saved["format"] != "delayed-position-trial-1"
        or saved["values"] != digest(positions)
        or saved["input"] != key
        or saved["route"] != doc["route"]
        or saved["scope"] != doc["scope"]
        or saved["pilot"] is not pilot
        or saved["code"] != T.software()
        or saved["methods"] != list(A.METHODS)
        or [(r["condition"], r["seed"]) for r in rows] != cases
    ):
        raise ValueError("position histories or order changed")
    y = np.load(io.BytesIO(positions), allow_pickle=False)
    if (
        not isinstance(y, np.ndarray)
        or y.dtype != np.float64
        or y.shape != (len(rows), len(A.METHODS), doc["available"], 2)
        or not np.isfinite(y).all()
        or not np.all(y[:, :, 0] == 0.0)
        or not np.all(y[:, 0] == np.asarray(doc["local"]))
    ):
        raise ValueError("unexpected estimate arrays")
    for row in rows:
        events = T.draw(doc, row["seed"], row["condition"])
        if digest(canonical([asdict(p) for p in events])) != row["messages"] or set(
            row["details"]
        ) != set(A.METHODS):
            raise ValueError("changed sensor schedule")
        for method, s in row["details"].items():
            readings = [k for entry in s["events"] for k in entry["updates"]]
            if (
                Counter(readings) != s["counts"]
                or len(readings) != len(events)
                or any(v["change_m"] < 0 for v in s["events"])
            ):
                raise ValueError("different handling of anchors")
            if method == "last" and s["counts"].get("used", 0) + s["counts"].get(
                "expired", 0
            ) != len(events):
                raise ValueError("unrelated fault in shift control")
    return digest(raw), y, rows


def measures(predicted, truth, details):
    distances = np.linalg.norm(predicted - truth, axis=1)
    return dict(
        n=len(truth),
        median_m=float(np.median(distances)),
        p95_m=float(np.quantile(distances, 0.95)),
        rms_m=float(np.sqrt(np.mean(distances**2))),
        worst_m=float(distances.max()),
        end_m=float(distances[-1]),
        largest_update_m=max((v["change_m"] for v in details["events"]), default=0.0),
        counts=details["counts"],
    )


def summarize(rows):
    output = {}
    for k in A.METHODS:
        by_case = {}
        for condition in T.NOISE:
            values = [r["methods"][k] for r in rows if r["condition"] == condition]
            counts = Counter()
            for r in values:
                counts.update(r["counts"])
            summary = {}
            for name in (
                "median_m",
                "p95_m",
                "rms_m",
                "worst_m",
                "end_m",
                "largest_update_m",
            ):
                v = [a[name] for a in values]
                summary[name] = dict(
                    median=float(np.median(v)), mean=float(np.mean(v)), worst=max(v)
                )
            by_case[condition] = dict(n=len(values), counts=dict(counts), **summary)
        output[k] = by_case
    return output


def rank(summary):
    def metric(method, key):
        return sum(
            w * summary[method][k][key]["mean"] for k, w in WEIGHTS.items()
        ) / sum(WEIGHTS.values())

    ranking = {
        k: [metric(k, "p95_m"), metric(k, "end_m")] for k in A.METHODS if k != "local"
    }
    return min(ranking, key=ranking.get), ranking


def run(out, number, pilot=False, verify=False):
    doc, key = T.inputs(out, number)
    folder = T.storage(out, number, pilot)
    trial, y, rows = load(folder, doc, key, pilot)
    labels = (out / str(number) / "reference.json").read_bytes()
    indices, truth = reference(labels, doc, key)
    results = []
    for row, estimated in zip(rows, y, strict=True):
        methods = {
            k: measures(z[indices], truth, row["details"][k])
            for k, z in zip(A.METHODS, estimated, strict=True)
        }
        results.append(
            dict(condition=row["condition"], seed=row["seed"], methods=methods)
        )
    summary = summarize(results)
    choice, ranking = rank(summary) if number == 22 else (None, None)
    record = dict(
        format="anchored-positions-score-1",
        scope=doc["scope"],
        pilot=pilot,
        route=number,
        code=T.software(),
        scorer=digest(Path(__file__).read_bytes()),
        trial=trial,
        complete=doc["complete"],
        available=doc["available"],
        total=doc["total"],
        reference=digest(labels),
        designated=len(doc["given"]["indices"]),
        scored=len(indices),
        input=key,
        summary=summary,
        choice=choice,
        selection_cost=ranking,
        rows=results,
    )
    return capture.record(folder / "summary.json", record, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("number", type=int, choices=present.SECTIONS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
