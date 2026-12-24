"""Offline comparison of same-window alternatives on a paired capture."""

from __future__ import annotations
import argparse
from pathlib import Path

import cv2
from rover_replay.records import parse, digest, canonical
from grip_depth.pair_review import read_arrays
from grasp_revisit import recording as R
from low_obstacles import screen as S
from . import choose as B


def read(folder):
    source = folder / "capture.json"
    if source.stat().st_size > 100_000:
        raise ValueError("capture metadata size")
    raw = source.read_bytes()
    spec = parse(raw)
    rgb, depth = read_arrays(folder / "frames.npz", spec["sha256"], extended=True)
    return raw, spec, R.prepare(spec, rgb, depth)


def describe(result):
    decisions = {}
    for name, d in result.decisions.items():
        summary = R.describe(d)
        if summary["proposal"] is not None:
            summary["proposal"]["measured_shift_mm"] = 1000 * B.shift(d.choice.pick)
        decisions[name] = summary
    return dict(status=result.status, sections=result.counts, decisions=decisions)


def review(folder, models, rule):
    raw, spec, record = read(folder)
    return dict(
        format="grip-search-inspection-1",
        scope="offline-diagnostic",
        approval=False,
        origin=spec["source"],
        run=spec["run_id"],
        capture=digest(raw),
        models=models.profiles,
        threshold=rule.key,
        first_ms=record.first_ms,
        last_ms=record.last_ms,
        search=digest(Path(B.__file__).read_bytes()),
        **describe(B.inspect(record, models, rule)),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "head", "surface", "weights", "threshold", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    doc = review(
        a.folder, R.Models.load(a.head, a.surface), S.Rule.load(a.weights, a.threshold)
    )
    print(
        R.save(a.output, canonical(doc) + b"\n", a.verify),
        doc["status"],
        {k: d["outcome"] for k, d in doc["decisions"].items()},
    )


if __name__ == "__main__":
    main()
