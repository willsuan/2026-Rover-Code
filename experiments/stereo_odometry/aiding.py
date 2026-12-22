"""Replay raw time-tagged attitude sensors against a completed visual-only run."""

from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from . import devon
from .attitude import Attitude, Reading, unit, exp
from .audit import reference, orientation, digest, score, summarize

LATITUDE = math.radians(75.0 + 22.0 / 60.0)


def sensor_rotation(axis, angle):
    return exp(-angle * unit(np.asarray(axis)))


def observations(source, stamps):
    cs = sensor_rotation([-0.015, -0.790, 0.612], -3.11).T
    cz = cs @ sensor_rotation([-0.013, -0.005, -0.999], 1.56)
    events = []
    for log, key in (("inclinometer", "tilt"), ("sun-sensor", "sun")):
        for line in devon.log(source, log):
            txt, x, y = line.split()
            t = devon.parse_time(txt)
            if not stamps[0] - 2_000_000 <= t <= stamps[-1]:
                continue
            a, b = math.radians(float(x)), math.radians(float(y))
            if key == "tilt":
                vector = cz @ np.array(
                    [
                        math.sin(a),
                        -math.sin(b) * math.cos(a),
                        -math.cos(b) * math.cos(a),
                    ]
                )
            else:
                vector = cs @ np.array(
                    [math.sin(b) * math.cos(a), math.sin(b) * math.sin(a), math.cos(b)]
                )
            events.append(Reading(t, key, tuple(map(float, vector))))
    return sorted(events, key=lambda r: r.time_us)


def apply(rows, method, initial, stamps, events, sun_gain):
    filt = Attitude(stamps[0], initial, LATITUDE, sun_gain=sun_gain)
    idx = 0
    aided = []
    disconnected = False
    for t, r in zip(stamps[1:], rows, strict=True):
        data = r["methods"][method]
        start = idx
        while idx < len(events) and events[idx].time_us <= t:
            idx += 1
        disconnected = disconnected or not data["accepted"]
        if disconnected:
            record = dict(
                accepted=False, reason="visual_chain_broken", solve_ns=data["solve_ns"]
            )
        else:
            tic = time.perf_counter_ns()
            pose = filt.step(t, np.asarray(data["transform"]), events[start:idx])
            ns = time.perf_counter_ns() - tic
            record = dict(
                accepted=True, transform=pose.tolist(), solve_ns=data["solve_ns"] + ns
            )
        aided.append(record)
    return aided, dict(counts=dict(filt.counts), innovations=filt.innovations)


def experiment(source, number, rows, method="stereo"):
    stamps = devon.times(source, number)
    begin = devon.SEQUENCES[number][0]
    if len(rows) != len(stamps) - 1 or any(
        r["first"] != begin + i
        or r["second"] != begin + i + 1
        or r["delta_us"] != stamps[i + 1] - stamps[i]
        for i, r in enumerate(rows)
    ):
        raise ValueError("unmatched_stamps")
    initial = orientation(source, number)
    observations_list = observations(source, stamps)
    records = [
        dict(
            first=r["first"],
            second=r["second"],
            delta_us=r["delta_us"],
            matching_ns=r["matching_ns"],
            tracks=r["tracks"],
            methods={"vision": r["methods"][method]},
        )
        for r in rows
    ]
    logs = {}
    for key, gain in (("tilt", 0.0), ("tilt_sun", 0.075)):
        increments, report = apply(
            rows, method, initial, stamps, observations_list, gain
        )
        for r, item in zip(records, increments, strict=True):
            r["methods"][key] = item
        logs[key] = report
    checksum = digest(records)
    _, gps = reference(source, number)
    scores = {
        m: score(records, initial, gps, m) for m in ("vision", "tilt", "tilt_sun")
    }
    return dict(
        scope="devon-independent-attitude",
        sequence=number,
        method=method,
        logs=logs,
        inputs=digest(rows),
        decision_digest=checksum,
        source=devon.SITE,
        rows=records,
        scores=scores,
        distance_m=float(np.linalg.norm(np.diff(gps, axis=0), axis=1).sum()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("visual", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--method", choices=["pnp", "stereo"], default="stereo")
    a = p.parse_args()
    before = json.loads(a.visual.read_bytes())
    if (
        before["scope"] != "devon-island-stereo-increments"
        or digest(before["rows"]) != before["decision_digest"]
    ):
        raise ValueError("changed_increments")
    result = experiment(a.source, before["sequence"], before["rows"], a.method)
    with a.output.open("x") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"), sort_keys=True)
        f.write("\n")
    print(json.dumps(summarize(result)))
