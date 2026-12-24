"""Measure sealed camera-only tracks with an independent surveyed position."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from rover_replay.records import digest
from study_io import opencv
from .. import aiding, attitude, audit
from . import capture, replay, source

METHODS = ("original", "relative", "rolling")


def rows(pairs, decisions):
    results = []
    for p, v in zip(pairs, decisions, strict=True):
        methods = {"original": dict(p.status, solve_ns=0)}
        for k in METHODS[1:]:
            methods[k] = (
                dict(accepted=True, transform=v[k], solve_ns=0)
                if v[k] is not None
                else dict(p.status, solve_ns=0)
            )
        results.append(
            dict(
                first=p.index - 1,
                second=p.index,
                delta_us=p.duration,
                matching_ns=0,
                tracks=len(p.tracks),
                methods=methods,
            )
        )
    return results


def metrics(records, initial, gps, method):
    value = audit.score(records, initial, gps, method)
    value.pop("compute_ms")
    value.pop("estimated_enu_prefix")
    return value


def compare(root, route, records):
    initial, gps = route.reference(root)
    visual = {k: metrics(records, initial, gps, k) for k in METHODS}
    tilt = {}
    if all(z["continuous"] for z in visual.values()):
        stamps = route.times(root)
        measurements = [
            s for s in aiding.observations(root, stamps) if s.source == "tilt"
        ]
        for k in METHODS:
            increments, info = aiding.apply(
                records, k, initial, stamps, measurements, 0.0
            )
            clock = [dict(matching_ns=0, methods={k: z}) for z in increments]
            tilt[k] = dict(counts=info["counts"], **metrics(clock, initial, gps, k))
    return dict(
        visual=visual,
        tilt=tilt,
        distance_m=float(np.linalg.norm(np.diff(gps, axis=0), axis=1).sum()),
    )


def run(root, number, folder, result, out, verify=False):
    opencv.serial()
    route = source.resolve(number)
    pairs, key = capture.load(root, number, folder)
    raw = result.read_bytes()
    data = replay.open_result(folder, number, pairs, key, raw)
    records = rows(pairs, data["rows"])
    motions = audit.digest(records)
    supported = [r for r in data["rows"] if not r["reason"]]
    counts = dict(Counter(r["reason"] or "adjusted" for r in data["rows"]))
    details = {
        k: float(np.median([r[k] for r in supported])) if supported else None
        for k in ("poses", "long_tracks", "landmarks", "before", "after")
    }
    doc = dict(
        format="stereo-window-score-1",
        scope="recorded",
        number=number,
        code=capture.files(aiding, attitude, audit, replay),
        driver=digest(Path(__file__).read_bytes()),
        capture=key,
        replay=digest(raw),
        motion=motions,
        counts=counts,
        medians=details,
        width=data["width"],
        measurement=data["measurement"],
        ratio=data["ratio"],
        iterations=data["iterations"],
        **compare(root, route, records),
    )
    opencv.verify()
    return capture.record(out, doc, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("number", type=int, choices=source.DEVELOPMENT + source.RESERVED)
    for k in ("folder", "result", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
