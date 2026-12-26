"""Calibrate synthetic planar residuals on a separate set of marker pairs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from grasp_revisit import recording as R
from rover_replay.records import canonical, digest, parse

from . import fixture as F, measure as M

START = 1287100000
PILOT = 1287102000
COUNT = 192
MAX_MM = 1.0


def signature(pilot):
    return dict(
        format="table-registration-errors-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        start=PILOT if pilot else START,
        count=24 if pilot else COUNT,
        layout=M.LAYOUT,
        numpy=np.__version__,
        opencv=cv.__version__,
        source={m.__name__: digest(Path(m.__file__).read_bytes()) for m in (F, M)},
        observer=digest(Path(__file__).read_bytes()),
    )


def quantile(scores):
    """One-indexed upper 95% order statistic on accepted fits only."""
    data = np.asarray(scores, float)
    if (
        data.ndim != 2
        or data.shape[1] != 2
        or len(data) < 19
        or not np.isfinite(data).all()
        or np.any(data[:, 0] < 0)
        or np.any(data[:, 1] <= 0)
    ):
        raise ValueError("invalid accepted registration scores")
    rank = (95 * (len(data) + 1) + 99) // 100
    fixed = float(np.sort(data[:, 0])[rank - 1])
    factor = float(np.sort(data[:, 0] / data[:, 1])[rank - 1])
    return dict(n=len(data), rank=rank, fixed_mm=fixed, multiplier=factor)


def fit(pilot):
    config = signature(pilot)
    scores = []
    observations = []
    actual = F.surveyed()
    for i in range(config["count"]):
        seed = config["start"] + i
        images = F.pair(seed, "common", actual)
        cameras = F.reported(actual, seed, "common")
        _, evidence = M.inspect(cameras, images)
        observations.append([digest(v.tobytes()) for v in images])
        if evidence.candidate is not None:
            scores.append(
                [
                    F.localization_mm(seed, "common", evidence.candidate),
                    evidence.scale_mm,
                ]
            )
        if (i + 1) % 24 == 0:
            print(i + 1, len(scores), flush=True)
    if len(set(k for row in observations for k in row)) != 2 * len(observations):
        raise ValueError("repeated calibration frame")
    return dict(
        **config,
        images_sha256=digest(canonical(observations)),
        scores=scores,
        limits=quantile(scores),
    )


@dataclass(frozen=True)
class Limits:
    fixed_mm: float
    multiplier: float
    key: str

    def radius(self, evidence):
        if evidence.candidate is None:
            return None
        if evidence.scale_mm is None:
            raise ValueError("scale requires independent witnesses")
        return evidence.scale_mm * self.multiplier

    def strict(self, evidence):
        radius = self.radius(evidence)
        return radius is not None and radius <= MAX_MM

    @classmethod
    def read(cls, path, pilot=False):
        raw = path.read_bytes()
        doc = parse(raw)
        meta = signature(pilot)
        limits = quantile(doc["scores"])
        if (
            canonical(doc) + b"\n" != raw
            or any(doc[k] != v for k, v in meta.items())
            or doc["limits"] != limits
            or limits["n"] > meta["count"]
        ):
            raise ValueError("changed uncertainty fit")
        return cls(limits["fixed_mm"], limits["multiplier"], digest(raw))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    cv.setNumThreads(1)
    doc = fit(args.pilot)
    print(doc["limits"], R.save(args.output, canonical(doc) + b"\n", args.verify))
    print(Limits.read(args.output, args.pilot))


if __name__ == "__main__":
    main()
