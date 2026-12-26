"""Fix a stationary-window disagreement limit on separate synthetic captures."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import cv2 as cv
import numpy as np
from grasp_revisit import recording as R, trial as T
from grip_search import archive as G
from rover_replay.records import canonical, digest, parse, seal
from . import motion as M, rays as K

COUNT = 240
START = 1280003000


def samples(seed, i):
    if i % 4 == 0:
        return G.Small(seed, "low", "holes")
    if i % 4 in (1, 2):
        return T.Scene(seed, T.SHIFTS[i % 4 - 1], "holes")
    return T.Scene(seed, T.barriers.CASES[(i // 4) % 6], "holes")


def unpack(item):
    spec, payload = item.images()
    if digest(payload) != spec["sha256"]:
        raise ValueError("capture bytes")
    with np.load(io.BytesIO(payload), allow_pickle=False) as f:
        return spec, f["rgb"], f["depth"]


def calibration(values):
    x = np.asarray(values)
    if x.ndim != 1 or len(x) != COUNT or not np.isfinite(x).all():
        raise ValueError("stationary scores")
    # Upper order statistic corresponding to a nominal 2% stationary tail.
    rank = (98 * (COUNT + 1) + 99) // 100
    limit = float(np.sort(x)[rank - 1])
    if not 0 < limit < 0.5:
        raise ValueError("unusable repeated observation")
    return limit


def identity(model):
    return dict(
        format="grasp-agreement-v1",
        scope="synthetic",
        count=COUNT,
        first_seed=START,
        model=model.key,
        code={
            s: digest(Path(path).read_bytes())
            for s, path in (
                ("rays", K.__file__),
                ("agreement", M.__file__),
                ("calibration", __file__),
                ("capture", T.scene.__file__),
                ("layout", G.__file__),
            )
        },
    )


def estimate(model):
    scores = {k: [] for k in M.METHODS}
    captures = []
    for i in range(COUNT):
        spec, rgb, z = unpack(samples(START + i, i))
        pair = R.prepare(spec, rgb, z).final
        captures.append(digest(canonical(spec)))
        measured = M.scores(M.calculate(pair, rgb, z, model))
        for k, value in measured.items():
            scores[k].append(value)
        if not (i + 1) % 24:
            print(i + 1, COUNT, flush=True)
    return dict(
        **identity(model),
        inputs=digest(canonical(captures)),
        scores=scores,
        limits={k: calibration(v) for k, v in scores.items()},
    )


def load(path, model):
    raw = path.read_bytes()
    doc = parse(raw)
    keys = identity(model)
    if (
        canonical(doc) + b"\n" != raw
        or {k: doc[k] for k in keys} != keys
        or set(doc["scores"]) != set(M.METHODS)
        or doc["limits"] != {k: calibration(v) for k, v in doc["scores"].items()}
    ):
        raise ValueError("disagreement limits changed")
    return doc["limits"], digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kernel", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    model = K.Model.load(a.kernel)
    raw = canonical(estimate(model)) + b"\n"
    if a.verify:
        if a.output.read_bytes() != raw:
            raise ValueError("different disagreement limits")
    else:
        seal(a.output, raw)
    print(load(a.output, model))


if __name__ == "__main__":
    main()
