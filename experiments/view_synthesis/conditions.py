"""Bind an image pair sequence to the frozen sparse odometry comparator.

The conditional experiment uses a camera transform recovered from the target
images. The causal comparator repeats only the last available increment.
Do not mix the two streams or bridge a failed interval.
"""

from __future__ import annotations
import argparse
import dataclasses
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, natural, parse, seal
from stereo_odometry import devon
from stereo_odometry.descriptors import Recovery
from stereo_odometry.motion import invert
from stereo_odometry.pipeline import estimate

ROUTES = dict(fit=21, dev=22, test=8)
BUDGET = 1150
MAX_GAP_US = 3_000_000
METHOD = "stereo"


def rigid(a):
    """Source optical coordinates to the query camera, metres."""
    m = np.asarray(a, dtype=np.float64)
    if (
        m.shape != (4, 4)
        or not np.isfinite(m).all()
        or not np.array_equal(m[3], [0, 0, 0, 1])
        or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=2e-7, rtol=0)
        or np.linalg.det(m[:3, :3]) < 0.999999
        or np.linalg.norm(m[:3, 3]) > 1.500001
        or np.trace(m[:3, :3]) < 1 + 2 * np.cos(0.600001)
    ):
        raise ValueError("camera transform")
    return m


def identity(split):
    seq = ROUTES[split]
    files = (devon.name(seq), "rover-traverse-logs.zip")
    return dict(
        version=1,
        split=split,
        sequence=seq,
        bounds=list(devon.SEQUENCES[seq]),
        files={k: devon.HASHES[k] for k in files},
        camera=dataclasses.asdict(devon.CAMERA),
        max_interval_us=MAX_GAP_US,
        method="RootSIFT-1150-stereo",
        convention="query_from_source",
    )


def generate(source, split):
    """Compute once without the satellite/attitude reference or label access."""
    matcher = Recovery(selective=False)
    data = estimate(
        devon.frames(source, ROUTES[split]),
        methods=(METHOD,),
        matcher=matcher,
        budget=BUDGET,
    )
    rows = []
    for row in data:
        m = row["methods"][METHOD]
        pose = (
            rigid(invert(np.array(m["transform"]))).tolist() if m["accepted"] else None
        )
        rows.append(
            dict(
                index=row["first"],
                dt_us=row["delta_us"],
                reason=m.get("reason"),
                query_from_source=pose,
            )
        )
    return dict(
        recipe=identity(split),
        rows=rows,
        opencv=cv.__version__,
        numpy=np.__version__,
    )


def check(obj, split, stamps):
    seq = ROUTES[split]
    start, last = devon.SEQUENCES[seq]
    if (
        set(obj) != {"recipe", "rows", "opencv", "numpy"}
        or canonical(obj["recipe"]) != canonical(identity(split))
        or not isinstance(obj["rows"], list)
        or len(obj["rows"]) != last - start
        or len(stamps) != len(obj["rows"]) + 1
    ):
        raise ValueError("condition recipe")
    for i, r in enumerate(obj["rows"]):
        if (
            set(r) != {"index", "dt_us", "reason", "query_from_source"}
            or natural(r["index"]) != i + start
            or natural(r["dt_us"], 1) != stamps[i + 1] - stamps[i]
            or (r["dt_us"] > MAX_GAP_US) != (r["reason"] == "capture_gap")
        ):
            raise ValueError("condition alignment")
        if r["reason"] is None:
            rigid(r["query_from_source"])
        elif (
            not isinstance(r["reason"], str)
            or not r["reason"]
            or r["query_from_source"] is not None
        ):
            raise ValueError("disconnected condition")
    return obj["rows"]


def load(source, directory, split):
    raw = (directory / (split + ".json")).read_bytes()
    rows = check(parse(raw), split, devon.times(source, ROUTES[split]))
    return rows, digest(raw)


def queries(rows):
    """One-step forecast skips right after a break, no alignment to target time."""
    previous = None
    for r in rows:
        now = None if r["reason"] is not None else rigid(r["query_from_source"])
        yield previous, now
        previous = now


def windows(source, split, rows):
    stream = iter(devon.frames(source, ROUTES[split]))
    i, t, frame = next(stream)
    for record, (prior, measured), (j, u, nxt) in zip(
        rows, queries(rows), stream, strict=True
    ):
        if record["index"] != i or j != i + 1 or record["dt_us"] != u - t:
            raise ValueError("stream alignment")
        yield i, frame, prior, measured, nxt
        i, t, frame = j, u, nxt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("split", nargs="+", choices=ROUTES)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for split in a.split:
        data = generate(a.source, split)
        rows = check(data, split, devon.times(a.source, ROUTES[split]))
        raw = canonical(data) + b"\n"
        path = a.directory / (split + ".json")
        if a.verify:
            if path.read_bytes() != raw:
                raise ValueError("conditions changed")
        else:
            seal(path, raw)
        print(
            split,
            len(rows),
            sum(r["reason"] is None for r in rows),
            digest(raw),
            flush=True,
        )


if __name__ == "__main__":
    main()
