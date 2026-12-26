"""Single-thread cost of the extra maps on one prepared pair of views."""

import argparse
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import cv2 as cv
import numpy as np

from active_grasp import bundles, calibrate
from grasp_revisit import recording as R
from rover_replay.records import canonical, seal
from . import models as M, data, observe as O


def timed(fn):
    wall, cpu = perf_counter_ns(), process_time_ns()
    result = fn()
    return result, [(process_time_ns() - cpu) * 1e-6, (perf_counter_ns() - wall) * 1e-6]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    b = bundles.load()
    cv.setNumThreads(0)
    policies, key = M.load(a.weights, a.pilot)
    counts = []
    preparation, model, combined = [], [], []
    for i in range(6 if a.pilot else 26):
        item = data.fixture("small", i, a.pilot)
        spec, rgb, depth = calibrate.unpack(item)
        pair = R.prepare(spec, rgb, depth).final
        obs, t = timed(lambda: O.extract(pair, rgb, depth, b.model))

        def maps():
            out = []
            for eye, camera in enumerate(obs.eyes):
                flat = np.flatnonzero(camera.keep)
                out.append(policies["paired"](obs.features(eye, flat)))
            return out

        predicted, q = timed(maps)
        if i >= 2:
            counts.append(sum(len(x) for x, _ in predicted))
            preparation.append(t)
            model.append(q)
            combined.append(np.add(t, q))

    def timing(x):
        return np.quantile(x, [0.50, 0.95], axis=0).tolist()

    report = dict(
        format="ray-pair-timing-v1",
        scope="synthetic",
        pilot=a.pilot,
        model=key,
        n=len(counts),
        supported=counts,
        unit="ms",
        columns=["cpu", "wall"],
        quantiles=[0.50, 0.95],
        parameters=sum(w.size for w in policies["paired"].weights),
        build=timing(preparation),
        inference=timing(model),
        total=timing(combined),
    )
    seal(a.output, canonical(report) + b"\n")
    print(report)


if __name__ == "__main__":
    main()
