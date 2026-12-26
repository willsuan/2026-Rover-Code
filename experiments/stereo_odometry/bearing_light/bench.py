"""Compare incremental camera costs in two method orders with exact online checks."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np

from rover_replay.records import digest
from ..centres import recording
from ..distant import bench as previous, stream as original
from ..exposure_transfer import capture as archive, reader
from ..trails import timing, record
from . import study, stream, capture


def timed(frames, source, variants, events, name, reverse):
    prepare = reader.Conditioner("adaptive")
    readers = {"joint": original.Reader("joint"), name: stream.Reader(name)}
    order = ("joint", name) if not reverse else (name, "joint")
    costs = {k: [] for k in order}
    expected = {event["end"]: event["methods"][name] for event in events}
    received = hashlib.sha256()
    for i, (row, state, exposure) in enumerate(
        zip(source["observations"], source["states"], frames, strict=True)
    ):
        number, stamp, pair = exposure
        received.update(memoryview(pair.left))
        received.update(memoryview(pair.right))
        view, actual = prepare.prepare(pair)
        if number != row["frame"] or stamp != row["stamp_us"] or actual != state:
            raise ValueError("different timed input")
        delta = np.asarray(row["transform"], float) if row["accepted"] else None
        for k in order:
            before = perf_counter_ns()
            changed, decision = readers[k].step(stamp, view, delta)
            elapsed = perf_counter_ns() - before
            output = None if changed is None else changed.tolist()
            if elapsed <= 0 or dict(row, transform=output) != variants[k][i]:
                raise ValueError("different timed motion")
            if (decision is not None) != (i in expected):
                raise ValueError("changed angular opportunity")
            if k == name and decision is not None and decision.summary() != expected[i]:
                raise ValueError("changed angular retry")
            if i:
                costs[k].append((i in expected, elapsed))
    if received.hexdigest() != source["received"]:
        raise ValueError("image digest changed")
    return costs


def benchmark(root, prior, bearings, folder, out, choice, selection):
    parallel = timing.preflight()
    name = study.frozen(folder, selection)["primary"]
    forecasts, key = capture.gather(
        root, prior, bearings, folder, "eval", choice=choice, selection=selection
    )
    reports = []
    for reverse in (False, True):
        merged = {"joint": [], name: []}
        views = {}
        for (n, v), (variants, events) in forecasts.items():
            source, _ = recording.reference(root, prior, n, v)
            frames = archive.receive(record.route(n).frames(root), n, v)
            trial = timed(frames, source, variants, events, name, reverse)
            views[f"{n:02d}-{v}"] = {k: previous.summary(x) for k, x in trial.items()}
            for k, x in trial.items():
                merged[k].extend(x)
            print(reverse, n, v, flush=True)
        reports.append(
            dict(views=views, total={k: previous.summary(x) for k, x in merged.items()})
        )
    return archive.write(
        out,
        dict(
            format="light-time-1",
            choice=selection,
            source=key,
            parallel=parallel,
            machine=platform.machine(),
            python=platform.python_version(),
            code=digest(Path(__file__).read_bytes()),
            orders=reports,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "bearings", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--choice", required=True)
    p.add_argument("--selection", required=True)
    print(benchmark(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
