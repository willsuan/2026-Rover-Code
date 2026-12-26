"""Independently replay every metric filter using one observation at a time."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from keyframe_motion import cohort
from rover_replay.records import digest
from . import capture, dataset, evaluate, select


def run(source, models, scores, destination, names=(), verify=False, progress=None):
    choice, readers, key = select.read(source, models)
    report, doc, rows, predictions = evaluate.read(scores, source.pilot, choice, key)
    methods = names or tuple(readers)
    if len(methods) != len(set(methods)) or set(methods) - set(readers):
        raise ValueError("invalid audit subset")
    data = source.open("test")
    if list(data.metadata) != rows or data.identities != doc["inputs"]:
        raise ValueError("different input archive")
    with predictions:
        for name in methods:
            reader = readers[name]
            poses, gates = reader.evaluate(data.sensor)
            if not np.array_equal(poses, predictions["pose_" + name]):
                raise ValueError("saved prediction differs")
            if progress:
                progress(name)
            stream = evaluate.audit_stream(
                reader, data.sensor, data.metadata, poses, gates, progress=progress
            )
            record = dict(
                format="precision-stream-1",
                scope="synthetic",
                pilot=source.pilot,
                result=report,
                driver=digest(Path(__file__).read_bytes()),
                method=name,
                agreement=stream,
            )
            yield name, cohort.store(destination / (name + ".json"), record, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    capture.arguments(p)
    for key in ("models", "scores", "destination"):
        p.add_argument(key, type=Path)
    p.add_argument("names", nargs="*")
    a = p.parse_args()
    for key, value in run(
        dataset.Source(capture.paths(a), a.pilot),
        a.models,
        a.scores,
        a.destination,
        a.names,
        a.verify,
        lambda s: print(s, flush=True),
    ):
        print(key, value, flush=True)


if __name__ == "__main__":
    main()
