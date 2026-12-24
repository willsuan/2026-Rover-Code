"""Load observation windows and separate raster and sweep labels."""

from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
from rover_replay.records import digest
from . import archive as A


@dataclass(frozen=True)
class Dataset:
    keys: dict
    scenes: tuple
    signals: tuple
    arrays: dict

    def learning(self):
        x = self.arrays
        mask = x["valid"].astype(bool)
        if not mask.any():
            raise ValueError("empty observation cohort")
        return x["inputs"][mask], x["coverage"][mask].astype("f4") / 16.0


def load(root, parts, *, pilot=False):
    if (
        not parts
        or len(set(parts)) != len(parts)
        or len(parts) > 1
        and not set(parts).issubset(A.FIT)
    ):
        raise ValueError("use one split at a time")
    keys = {}
    rows = []
    photos = []
    buffers = {}
    at = 0
    for part in parts:
        repo = A.repository(root, part, pilot)
        keys[part] = repo.inventory()[1]
        for j, (r, x) in enumerate(repo.read()):
            fixture, sizes = A.fixture(part, j, pilot=pilot)
            if (
                r["scene"] != asdict(fixture)
                or r["frames"] != list(sizes)
                or [not bool(k) for k in r["issues"]]
                != x["valid"].astype(bool).tolist()
            ):
                raise ValueError("different exposure sequence")
            rows.append(fixture)
            photos.append(r["signal"])
            if not buffers:
                n = sum(A.count(k, pilot) for k in parts)
                buffers = {k: np.empty((n, *v.shape), v.dtype) for k, v in x.items()}
            for k, v in x.items():
                buffers[k][at] = v
            at += 1
    if at != len(buffers["valid"]):
        raise ValueError("incomplete split")
    data = Dataset(keys, tuple(rows), tuple(photos), buffers)
    separate(data)
    return data


def separate(*groups):
    seeds = [item.seed for d in groups for item in d.scenes]
    exposures = [k for d in groups for k in d.signals]
    if len(set(seeds)) != len(seeds) or len(set(exposures)) != len(exposures):
        raise ValueError("repeated obstacle scene")


def code():
    return {**A.code(), "loader": digest(Path(__file__).read_bytes())}
