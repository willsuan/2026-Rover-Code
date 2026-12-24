"""Split off discrete anchor opportunities and withhold every other survey position."""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

from rover_replay.records import digest
from study_io import opencv
from .. import devon, aiding, attitude
from ..window import source, capture, replay, score
from . import stream

SECTIONS = (22, 20, 12)


def schedule(times):
    if len(times) < 2 or any(t <= s for s, t in zip(times, times[1:])):
        raise ValueError("invalid route stamps")
    use = []
    previous = times[0]
    for i, t in enumerate(times):
        if t - previous >= 15 * stream.SECOND and times[-1] - t >= 30 * stream.SECOND:
            use.append(i)
            previous = t
    return use


def partition(times, reference):
    allowed = schedule(times)
    if len(allowed) < 3:
        raise ValueError("insufficient anchor opportunities")
    if (
        reference.shape != (len(times), 2)
        or not np.isfinite(reference).all()
        or (reference[0] != 0).any()
    ):
        raise ValueError("invalid receiver track")
    withheld = np.ones(len(times), dtype=bool)
    withheld[0] = False
    withheld[allowed] = False
    return dict(indices=allowed, xy=reference[allowed].tolist()), dict(
        indices=np.flatnonzero(withheld).tolist(), xy=reference[withheld].tolist()
    )


def path(root, orientation, pairs, decisions, times):
    records = score.rows(pairs, decisions)
    tilts = [r for r in aiding.observations(root, times) if r.source == "tilt"]
    outputs, info = aiding.apply(records, "rolling", orientation, times, tilts, 0.0)
    pos = [np.zeros(3)]
    q = orientation
    for step in outputs:
        if not step["accepted"]:
            break
        motion = np.asarray(step["transform"], float)
        pos.append(pos[-1] + q @ motion[:3, 3])
        q = q @ motion[:3, :3]
    return np.stack(pos)[:, :2], info["counts"]


def run(root, number, folder, result, out, verify=False):
    opencv.serial()
    route = source.resolve(number)
    pairs, key = capture.load(root, number, folder)
    raw = result.read_bytes()
    doc = replay.open_result(folder, number, pairs, key, raw)
    if (doc["width"], doc["ratio"], doc["iterations"], doc["measurement"]) != (
        4,
        0.1,
        6,
        "original",
    ):
        raise ValueError("unexpected camera estimator")
    stamps = route.times(root)
    initial, reference = route.reference(root)
    local, counts = path(root, initial, pairs, doc["rows"], stamps)
    n = len(local)
    times = stamps[:n]
    given, held = partition(times, reference[:n, :2])
    values = dict(
        format="camera-position-opportunities-1",
        scope="recorded-with-simulated-fixes",
        route=number,
        complete=n == len(stamps),
        available=n,
        total=len(stamps),
        tilt=counts,
        source=key,
        camera=digest(raw),
        steps=capture.files(source, capture, replay, score, devon, attitude, aiding),
        driver=digest(Path(__file__).read_bytes()),
        times=times,
        local=local.tolist(),
        given=given,
    )
    sub = out / str(number)
    tag = capture.record(sub / "input.json", values, verify)
    label = dict(
        format="withheld-camera-positions-1",
        scope=values["scope"],
        input=tag,
        route=number,
        values=held,
    )
    return tag, capture.record(sub / "reference.json", label, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("number", type=int, choices=SECTIONS)
    for k in ("folder", "result", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    print(*run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
