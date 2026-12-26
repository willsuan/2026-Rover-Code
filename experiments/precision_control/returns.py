"""Describe first-return geometry and a clock-defined final-approach subset."""

from __future__ import annotations

import argparse
from io import StringIO
from pathlib import Path
import csv

import numpy as np
from rover_dynamics.scores import paired
from rover_replay.records import canonical, digest, parse, seal

from . import ledger as L
from .velocity import ledger as V

CSV = "returns.csv"
JSON = "returns.json"
METRICS = ("before_m", "receipt_m", "later_m", "request_drop_mps", "speed_drop_mps")
HEADER = (
    "part",
    "index",
    "arm",
    "first_gap_ms",
    "receipt_ms",
    "can_steer",
    "support_delay_ms",
    *METRICS,
)


def measure(lost, x, law):
    from trajectory_study.route import local

    begin = lost[0]
    end = begin + 8
    if lost != list(range(begin, end)) or begin % 2 or not 12 <= begin <= 54:
        raise ValueError("different test loss")
    active = law["original"]["decisions"] > end // 2
    slots = [begin * 100, end * 100, int(active)]
    if law["declined"]:
        return [*slots, None, *([None] * len(METRICS))]
    support = np.flatnonzero(x["supported"][end - 1 :])
    delay = int(support[0]) * 100 if len(support) else None
    points = np.array([begin - 2, end - 1, end, end + 2])
    z = x["estimate"][points]
    truth = x["poses"][5 * points]
    difference = local(z, z[0]) - local(truth, truth[0])
    distance = np.linalg.norm(difference[1:, :2], axis=1)

    def block(at):
        start = (at - 2) * 5
        stop = at * 5
        speed = (
            np.linalg.norm(
                np.diff(x["poses"][start : stop + 1, :2], axis=0), axis=1
            ).sum()
            / 0.2
        )
        return np.array([x["commands"][start:stop].mean(), speed])

    drop = block(begin) - block(end)
    return [*slots, delay, *map(float, (*distance, *drop))]


def capture(root, origin, parts, pilot, velocity):
    import cv2
    from study_io import opencv
    from . import archive, simulate
    from .velocity import archive as second

    opencv.serial()
    cv2.setRNGSeed(30)
    bank = simulate.S.setup(True)
    source = second if velocity else archive
    text = StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(HEADER)
    for part in parts:
        stream = source.source(root, part, bank, pilot)
        if stream.inventory()[1] != origin["manifests"][part]:
            raise ValueError("different loss histories")
        for row, raw in stream.read():
            for j, arm in enumerate(stream.recipe["arms"]):
                x = {key: v[j] for key, v in raw.items()}
                data = measure(row["lost"], x, row["arms"][arm]["summary"])
                writer.writerow([part, row["index"], arm, *data])
    return text.getvalue().encode("ascii")


def decode(line, arm, physical):
    begin, end, active = map(int, line[3:6])
    if (
        not 1200 <= begin <= 5400
        or begin % 200
        or end - begin != 800
        or active != int(physical["calls"] > end // 200)
    ):
        raise ValueError("changed return clock")
    delay = int(line[6]) if line[6] else None
    if delay is not None and (
        delay % 100
        or not 0 <= delay <= 8200 - end
        or arm == "local"
        or (arm in ("precision", "keyframe", "weighted", "direct") and delay % 200)
    ):
        raise ValueError("invalid support clock")
    if physical["declined"]:
        if any(line[6:]):
            raise ValueError("return after refusal")
        values = {}
    else:
        samples = np.array(line[7:], dtype=float)
        if not np.isfinite(samples).all() or (samples[:3] < 0).any():
            raise ValueError("missing return diagnostic")
        values = dict(zip(METRICS, samples.tolist(), strict=True))
    return dict(physical, **values, delay=delay, active=bool(active), end=end)


def describe(rows, arms):
    result = {}
    for arm in arms:
        drives = [z[arm] for z in rows]
        started = [z for z in drives if not z["declined"]]
        result[arm] = dict(
            arrivals=sum(z["success"] for z in drives),
            strikes=sum(z["strike"] for z in drives),
            started=len(started),
            active=sum(z["active"] for z in started),
            immediate=sum(z["delay"] == 0 for z in started),
            by_200_ms=sum(
                z["delay"] is not None and z["delay"] <= 200 for z in started
            ),
            unsupported=sum(z["delay"] is None for z in started),
            slowing=sum(z["speed_drop_mps"] > 0 for z in started),
            reducing_request=sum(z["request_drop_mps"] > 0 for z in started),
            departures={
                k: L.describe(np.array([z[k] for z in started])) for k in METRICS
            }
            if started
            else None,
        )

    def masks(arm):
        return {k: np.array([z[arm][k] for z in rows]) for k in ("success", "strike")}

    contrasts = {}
    a = masks(arms[0])
    ids = np.array([z["_id"] for z in rows])
    for ref in arms[1:]:
        b = masks(ref)
        contrasts[ref] = dict(
            gains=ids[a["success"] & ~b["success"]].tolist(),
            losses=ids[b["success"] & ~a["success"]].tolist(),
            added=ids[a["strike"] & ~b["strike"]].tolist(),
            removed=ids[b["strike"] & ~a["strike"]].tolist(),
            change=paired(a, b)["candidate_minus_reference"] if len(rows) > 1 else None,
        )
    return dict(n=len(rows), arms=result, candidate=arms[0], minus=contrasts)


def summarize(data, panels, parts, arms):
    stream = csv.reader(StringIO(data.decode("ascii")))
    if tuple(next(stream, ())) != HEADER:
        raise ValueError("different return statistics")
    data = []
    for part in parts:
        for index, trial in enumerate(panels[part]):
            row = {}
            for arm in arms:
                line = next(stream, [])
                if len(line) != len(HEADER) or line[:3] != [part, str(index), arm]:
                    raise ValueError("return trial order")
                row[arm] = decode(line, arm, trial[arm])
            if len({z["end"] for z in row.values()}) != 1:
                raise ValueError("inconsistent return times")
            row["_id"] = f"{part}/{index}"
            data.append(row)
    if next(stream, None) is not None:
        raise ValueError("extra return rows")
    groups = dict(
        all=data,
        earlier=[z for z in data if z[arms[0]]["end"] <= 5200],
        overlap=[z for z in data if z[arms[0]]["end"] > 5200],
    )
    return {key: describe(rows, arms) if rows else None for key, rows in groups.items()}


def release(evidence, out, *, archive=None, velocity=False, pilot=False, verify=False):
    module = V if velocity else L
    parts = ("combined", "repeat") if velocity else ("combined",)
    key = module.verify(evidence, pilot)
    panels = module.read((evidence / L.CSV).read_bytes(), pilot)
    origin = parse((evidence / L.JSON).read_bytes())["origin"]
    if archive is None:
        events = (out / CSV).read_bytes()
    else:
        events = capture(archive, origin, parts, pilot, velocity)
    report = dict(
        format="precision-return-1",
        scope="synthetic",
        source=key,
        csv=digest(events),
        supplementary=True,
        pilot=pilot,
        bootstrap=dict(samples=4000, seed=2731),
        groups=summarize(events, panels, parts, module.ARMS),
    )
    raw = canonical(L.rounded(report)) + b"\n"
    for name, content in ((CSV, events), (JSON, raw)):
        if verify or archive is None:
            if (out / name).read_bytes() != content:
                raise ValueError("changed return evidence")
        else:
            seal(out / name, content)
    return digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--archive", type=Path)
    for flag in ("velocity", "pilot", "verify"):
        p.add_argument("--" + flag, action="store_true")
    print(release(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
