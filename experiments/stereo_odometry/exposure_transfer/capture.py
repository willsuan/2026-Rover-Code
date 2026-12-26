"""Seal full chronological image replays before allowing a position comparison."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
from time import perf_counter_ns

import cv2

from rover_replay.records import canonical, digest, parse, seal
from study_io import opencv
from ..trails import record, timing
from . import faults, reader

SPLITS = dict(dev=faults.DEVELOPMENT, check=faults.CHECK, eval=faults.EVALUATE)


def tasks(split):
    if split not in SPLITS:
        raise ValueError("unknown transfer split")
    views = ("original",) if split == "check" else faults.VIEWS
    methods = ("raw", "adaptive") if split == "check" else reader.METHODS
    return tuple((s, v, m) for s in SPLITS[split] for v in views for m in methods)


def identity(section):
    import _stereo_patch
    import _stereo_window

    if section not in (*faults.DEVELOPMENT, *faults.CHECK, *faults.EVALUATE):
        raise ValueError("unavailable section")
    sources = (
        faults,
        reader,
        reader.optics,
        _stereo_patch,
        _stereo_window,
        timing,
        opencv,
    )
    return dict(
        format="stereo-radiometry-1",
        parallel=opencv.verify(),
        camera=record.identity(record.route(section)),
        sources={m.__name__: digest(Path(m.__file__).read_bytes()) for m in sources},
        driver=digest(Path(__file__).read_bytes()),
    )


def receive(frames, section, view):
    # Keep the intervention outside the estimator. It sees none of the
    # pristine pixels, sample identities or intervention metadata.
    for i, (number, stamp, pair) in enumerate(frames):
        yield number, stamp, faults.apply(pair, section, i, view)


@dataclass
class Run:
    rows: list
    states: list
    pixels: str
    setup: int
    times: list

    def evidence(self):
        return dict(observations=self.rows, states=self.states, received=self.pixels)


def run(frames, mode):
    cv2.setRNGSeed(86)
    begin = perf_counter_ns()
    stream = reader.Reader(mode)
    setup = perf_counter_ns() - begin
    pixel_hash = hashlib.sha256()
    rows, states, times = [], [], []
    for i, (number, stamp, pair) in enumerate(frames):
        pair = replace(pair, left=pair.left.view(), right=pair.right.view())
        for image in (pair.left, pair.right):
            image.flags.writeable = False
            pixel_hash.update(memoryview(image))
        begin = perf_counter_ns()
        a, b = stream.trails.attempts, stream.trails.substitutions
        result, state = stream.update(i, stamp * 1000, pair)
        row = record.observation(
            number,
            stamp,
            result,
            stream.trails.attempts - a,
            stream.trails.substitutions - b,
        )
        rows.append(row)
        states.append(state)
        times.append(perf_counter_ns() - begin)
    return Run(rows, states, pixel_hash.hexdigest(), setup, times)


def path(folder, section, view, method):
    return folder / f"{section:02d}-{view}-{method}.json"


def write(path, value, verify=False):
    blob = canonical(value)
    if verify:
        if path.read_bytes() != blob:
            raise ValueError("changed transfer evidence")
    else:
        seal(path, blob)
    return digest(blob)


def raw_identity(route, rows):
    return digest(
        canonical(
            dict(method="reduced", identity=record.identity(route), observations=rows)
        )
    )


def validate(case, obj, source, stamps):
    section, view, mode = case
    info = obj["evidence"]
    rows, states = info["observations"], info["states"]
    origin = source["camera"]["route"]["first"]
    size = source["camera"]["route"]["last"] - origin + 1
    if (
        obj["identity"] != source
        or obj["view"] != view
        or obj["method"] != mode
        or source["camera"]["route"]["number"] != section
        or digest(canonical(info)) != obj["digest"]
        or len(info["received"]) != 64
        or not (len(rows) == len(stamps) == len(states) == size)
        or rows[0]["reason"] != "initial"
    ):
        raise ValueError("mismatched image stream")
    for i, (row, state, stamp) in enumerate(zip(rows, states, stamps, strict=True)):
        gap = i > 0 and (stamp - stamps[i - 1]) > record.capture.GAP
        if (
            row["frame"] != i + origin
            or row["stamp_us"] != stamp
            or row["accepted"] is not (row["transform"] is not None)
            or row["recovery"] not in (0, 1)
            or row["replaced"] not in (0, 1)
            or row["replaced"] > row["recovery"]
            or ((row["reason"] == "capture_gap") != gap)
            or (gap and row["accepted"])
            or state not in (*reader.AVAILABLE[mode], "unusable")
            or ((state == "unusable") != (row["reason"] == "unusable"))
        ):
            raise ValueError("inconsistent transfer observation")
    return info


def load(folder, case, source, stamps):
    blob = path(folder, *case).read_bytes()
    obj = parse(blob)
    if blob != canonical(obj):
        raise ValueError("noncanonical transfer stream")
    return validate(case, obj, source, stamps), digest(blob)


def inspect_split(root, references, folder, split, *, verify=True):
    """Check every paired exposure before a separate survey pass."""
    sources, stamps, originals, received, trials, receipts = {}, {}, {}, {}, {}, {}
    for case in tasks(split):
        section, view, mode = case
        if section not in sources:
            sources[section] = identity(section)
            route = record.route(section)
            stamps[section] = route.times(root)
            originals[str(section)] = record.load(references, route, "reduced")[1]
        info, key = load(folder, case, sources[section], stamps[section])
        if view == "original" and mode == "raw":
            raw = raw_identity(record.route(section), info["observations"])
            if raw != originals[str(section)]:
                raise ValueError("unchanged Trails recording did not reproduce")
        image = received.setdefault((section, view), info["received"])
        if image != info["received"]:
            raise ValueError("methods saw different pixels")
        trials[case] = info
        receipts[path(folder, *case).name] = key
    if len(set(received.values())) != len(received):
        raise ValueError("unexpected duplicate exposure history")
    manifest = dict(
        format="radiometry-split-1", split=split, reduced=originals, trials=receipts
    )
    key = write(folder / f"{split}.json", manifest, verify)
    return trials, key


def collect(root, references, folder, split, *, verify=False, progress=None):
    timing.preflight()
    for case in tasks(split):
        section, view, mode = case
        route = record.route(section)
        out = path(folder, *case)
        source = identity(section)
        if verify or not out.exists():
            frames = receive(route.frames(root), section, view)
            data = run(frames, mode).evidence()
            body = dict(
                identity=source,
                view=view,
                method=mode,
                evidence=data,
                digest=digest(canonical(data)),
            )
            validate(case, body, source, route.times(root))
            write(out, body, verify)
        load(folder, case, source, route.times(root))
        if progress:
            progress(out.name)
    return inspect_split(root, references, folder, split, verify=verify)[1]


def arguments(p):
    p.add_argument("root", type=Path, help="local camera archives and traverse log")
    p.add_argument("references", type=Path, help="prior reduced Trails records")
    p.add_argument("folder", type=Path, help="private transfer output")
    p.add_argument("split", choices=SPLITS)
    p.add_argument("--verify", action="store_true")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    print(collect(**vars(p.parse_args()), progress=lambda s: print(s, flush=True)))


if __name__ == "__main__":
    main()
