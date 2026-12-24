"""Inject time-labelled anchors and freeze every position before scoring."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import io
import math
import numpy as np

from rover_replay.records import canonical, digest, parse
from ..window import capture
from . import alignment, present, stream

NOISE = ("primary", "noisy", "outage", "outlier", "bias", "expired")
SEEDS = {22: (873787, 16), 20: (873809, 48), 12: (873863, 48)}
ORIGIN = stream.Source(1, "camera-center", "local-enu", "subsampled-positions")


def inputs(out, number):
    root = out / str(number)
    raw = (root / "input.json").read_bytes()
    doc = parse(raw)
    stamps = doc["times"]
    n = doc["available"]
    if (
        doc["format"] != "camera-position-opportunities-1"
        or doc["scope"] != "recorded-with-simulated-fixes"
        or doc["route"] != number
        or len(stamps) != n
        or doc["complete"] != (n == doc["total"])
        or n > doc["total"]
        or doc["given"]["indices"] != present.schedule(stamps)
        or doc["driver"] != digest(Path(present.__file__).read_bytes())
        or np.shape(doc["local"]) != (n, 2)
        or doc["local"][0] != [0.0, 0.0]
        or np.shape(doc["given"]["xy"]) != (len(doc["given"]["indices"]), 2)
    ):
        raise ValueError("inconsistent stereo track or anchors")
    return doc, digest(raw)


def draw(doc, seed, condition):
    t = doc["times"]
    ids = doc["given"]["indices"]
    rng = np.random.default_rng(seed)
    offsets = rng.uniform(0.1, 1.5, len(ids))
    noise = rng.normal(size=(len(ids), 2))
    angle = rng.uniform(-math.pi, math.pi, len(ids))
    sigma = 0.35 if condition == "noisy" else 0.08
    if condition not in NOISE:
        raise ValueError("unexpected disturbance")
    events = []
    for j, (i, p) in enumerate(zip(ids, doc["given"]["xy"], strict=True)):
        if (
            condition == "outage"
            and abs(t[i] - (t[0] + t[-1]) // 2) < 45 * stream.SECOND
        ):
            continue
        x, y = p + sigma * noise[j]
        if condition == "outlier" and (j + 1) % 5 == 0:
            x += 4.0 * math.cos(angle[j])
            y += 4.0 * math.sin(angle[j])
        if condition == "bias" and (t[i] - t[0]) * 3 >= t[-1] - t[0]:
            x += 0.6
        delay = round(float(offsets[j]) * stream.SECOND)
        if condition == "expired" and (j + 1) % 3 == 0:
            delay += 5 * stream.SECOND
        events.append(
            stream.Point(ORIGIN, i, t[i], t[i] + delay, float(x), float(y), sigma)
        )
    return sorted(events, key=lambda p: p.receipt_us)


def observe(doc, events, method):
    t = doc["times"]
    path = doc["local"]
    observer = stream.Register(method, ORIGIN, t[0])
    details = []
    estimates = np.zeros((len(t), 2))
    idx = 0
    for i in range(1, len(t)):
        start = idx
        while idx < len(events) and events[idx].receipt_us <= t[i]:
            idx += 1
        current = observer.push(i, t[i], complex(*path[i]), events[start:idx])
        if idx != start:
            transform = current.transform
            details.append(
                dict(
                    index=i,
                    updates=list(current.reasons),
                    change_m=current.displaced_m,
                    scale=abs(transform.slope),
                    angle_rad=math.atan2(transform.slope.imag, transform.slope.real),
                )
            )
        estimates[i] = (current.estimated.real, current.estimated.imag)
    if idx != len(events):
        raise ValueError("undelivered final opportunity")
    labels = Counter(k for row in details for k in row["updates"])
    return estimates, dict(events=details, counts=dict(labels))


def cases(number, pilot):
    if pilot:
        if number != 22:
            raise ValueError("use the development route for the pilot")
        seeds = (873733,)
    else:
        seed, n = SEEDS[number]
        seeds = range(seed, seed + n)
    return [(c, s) for s in seeds for c in NOISE]


def software():
    return capture.files(stream, alignment, present) | {
        "driver": digest(Path(__file__).read_bytes())
    }


def storage(out, number, pilot):
    return out / str(number) / ("pilot" if pilot else "complete")


def run(out, number, pilot=False, verify=False, progress=None):
    doc, key = inputs(out, number)
    rows = []
    values = []
    for i, (condition, seed) in enumerate(cases(number, pilot)):
        events = draw(doc, seed, condition)
        metadata = {}
        poses = []
        for k in alignment.METHODS:
            xy, metadata[k] = observe(doc, events, k)
            poses.append(xy)
        values.append(np.stack(poses))
        rows.append(
            dict(
                seed=seed,
                condition=condition,
                messages=digest(canonical([asdict(p) for p in events])),
                details=metadata,
            )
        )
        if progress and (i + 1) % 24 == 0:
            progress(i + 1)
    buf = io.BytesIO()
    np.save(buf, np.stack(values), allow_pickle=False)
    root = storage(out, number, pilot)
    archive = capture.publish(root / "positions.npy", buf.getvalue(), verify)
    record = dict(
        format="delayed-position-trial-1",
        scope=doc["scope"],
        input=key,
        route=number,
        code=software(),
        methods=list(alignment.METHODS),
        pilot=pilot,
        values=archive,
        rows=rows,
    )
    return capture.record(root / "decisions.json", record, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("number", type=int, choices=present.SECTIONS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda n: print(n, flush=True)))


if __name__ == "__main__":
    main()
