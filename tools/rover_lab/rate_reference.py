"""Score an already sealed motion recording against separately logged body poses."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from rover_replay.records import parse, canonical, digest, identifier, finite, natural
from rate_review import review, read, save, METHODS


def score(recording, report, reference):
    doc = review(recording)
    if canonical(doc) + b"\n" != report:
        raise ValueError("review bytes do not match the recording")
    source = parse(reference)
    if (
        type(source) is not dict
        or set(source)
        != {"format", "key", "origin", "source", "independent", "readings"}
        or source["format"] != "initial-body-poses-1"
        or source["key"] != doc["key"]
        or source["independent"] is not True
        or source["origin"] != doc["origin"]
        or identifier(source["source"]) == doc["launch"]["source"]
        or type(source["readings"]) is not list
        or len(source["readings"]) != len(doc["blocks"])
    ):
        raise ValueError("unmatched independent pose reference")
    actual = []
    for z, r in zip(doc["blocks"], source["readings"], strict=True):
        if (
            type(r) is not dict
            or set(r) != {"taken_ms", "x_m", "y_m", "yaw_rad", "valid"}
            or natural(r["taken_ms"]) != z["taken_ms"]
            or r["valid"] is not True
        ):
            raise ValueError("unaligned or invalid reference")
        q = (r["x_m"], r["y_m"], r["yaw_rad"])
        if not finite(*q) or max(map(abs, q)) > 100:
            raise ValueError("reference bounds")
        actual.append(q)
    result = {}
    for k in METHODS:
        estimated = [z["observer"][k]["pose"] for z in doc["blocks"]]
        pose = np.array([[a["x"], a["y"], a["yaw"]] for a in estimated])
        delta = pose - np.array(actual)
        dist = np.linalg.norm(delta[:, :2], axis=1)
        yaw = abs(np.arctan2(np.sin(delta[:, 2]), np.cos(delta[:, 2])))
        large = np.flatnonzero(dist > 0.08)
        result[k] = dict(
            mean_m=float(dist.mean()),
            peak_m=float(dist.max()),
            end_m=float(dist[-1]),
            end_yaw_rad=float(yaw[-1]),
            first_above_80mm_ms=doc["blocks"][large[0]]["taken_ms"]
            if len(large)
            else None,
        )
    return dict(
        format="rate-reference-score-1",
        origin=doc["origin"],
        key=doc["key"],
        review_sha256=digest(report),
        reference_sha256=digest(reference),
        input_sha256=doc["input_sha256"],
        source=source["source"],
        first_direction_conflict_ms=doc["first_direction_conflict_ms"],
        methods=result,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("recording", "report", "reference", "score"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    try:
        result = score(read(a.recording), read(a.report), read(a.reference))
        print(save(a.score, result, a.verify))
    except (
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        OSError,
        RecursionError,
    ) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
