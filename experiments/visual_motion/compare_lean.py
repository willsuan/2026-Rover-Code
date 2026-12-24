"""Compare reduced and complete camera computation on identical trials."""

from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import cv2
from rover_replay.records import canonical, digest, seal

from . import (
    archive as A,
    scene as V,
    evidence as E,
    fusion as F,
    evaluate as D,
    cohort as C,
    lean as L,
    bench,
)


def load(root, prior, weights, reduced, *, pilot=False):
    ids = C.sources(root, pilot=pilot)
    suite = D.Suite.load(prior, weights, ids, pilot=pilot)
    models = {"full": suite.models[F.PRIMARY]}
    for k in L.OPTIONS:
        models[k] = L.load(reduced, k, ids, pilot=pilot)
    return suite.local, models


def performance(panel, layout, observer, models):
    endpoints = {}
    details = {}
    for name, model in models.items():
        view = L.narrow(panel, name).view(layout)
        b = E.encode(view, observer)
        y = model(b)
        missing = ~b.valid[..., 1:].any(-1)
        if not np.array_equal(y.velocity[missing], b.local[missing]):
            raise ValueError("different fallback")
        error = np.linalg.norm(y.track(b)[..., :2] - panel.truth[..., :2], axis=-1)
        end = error[:, -1]
        endpoints[name] = end
        details[name] = dict(
            end_m=D.stats(end),
            path_m=D.stats(error.mean(axis=-1)),
            over_80mm=int((end > 0.08).sum()),
            absent=int(missing.sum()),
            objective=float(end.mean() + 0.25 * np.percentile(end, 95)),
        )
    for name in L.OPTIONS:
        details[name]["minus_full"] = D.paired(endpoints[name], endpoints["full"])
    return details


def pixels(repo, index, observer, models, times):
    name = repo.recipe["part"]
    row, x = next(repo.read(index=index))
    c = V.draw(repo.recipe["seed"], name, index)
    inputs, _ = V.acquire(c)
    if (
        V.identify(
            [
                v
                for pair in inputs.frames
                if pair is not None
                for v in (pair.left, pair.right)
            ]
        )
        != row["exposures"]
    ):
        raise ValueError("different stereo recording")
    tracks = {
        k: L.track(k, "none", V.MOUNT, inputs.start_up, inputs.frames[0], m)
        for k, m in models.items()
    }
    results = {k: [] for k in L.ALL}
    for j in range(V.COUNT):
        u = inputs.command[5 * j : 5 * j + 5]
        w = inputs.gyro[5 * j : 5 * j + 6]
        flag = "missing" if j in c.dropped or j + 1 in c.dropped else "complete"
        offset = (j + index) % len(L.ALL)
        for k in L.ALL[offset:] + L.ALL[:offset]:
            t = perf_counter_ns()
            item = tracks[k].update(j + 1, u, None, w, inputs.frames[j + 1])
            elapsed = perf_counter_ns() - t
            times[flag][k].append(elapsed)
            if (
                not np.array_equal(item.optical.solutions, L.mask(x["images"][j], k))
                or not np.array_equal(item.optical.quality, x["quality"][j])
                or not np.array_equal(item.summary, x["raw"][j, [0, 1, 8]])
            ):
                raise ValueError(f"changed pixel observation {name} {index} {j} {k}")
            results[k].append(item.motion)
    expected = E.S.Evidence.select(x["raw"][None], "none")
    high = {}
    for k, m in models.items():
        v = E.View(expected, L.mask(x["images"], k)[None], x["quality"][None])
        b = E.encode(v, observer)
        high[k] = bench.differences(b, m(b), results[k])
    return dict(index=index, errors=high)


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "prior", "weights", "reduced", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--timing", type=Path)
    p.add_argument("--test", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    observer, models = load(a.archive, a.prior, a.weights, a.reduced, pilot=a.pilot)
    sections = V.EVAL if a.test else ("dev",)
    sources = {}
    scores = {}
    replays = {}
    times = defaultdict(lambda: defaultdict(list))
    for name in sections:
        v = C.load(a.archive, (name,), pilot=a.pilot)
        sources.update(v.identities)
        scores[name] = {
            mode: performance(v, mode, observer, models) for mode in E.MODES
        }
        if a.timing:
            repo = A.repository(a.archive, name, pilot=a.pilot)
            # Spread windows over the complete split. Fix trials before timing.
            n = 1 if a.pilot else (6 if a.test else 48)
            ids = np.linspace(0, len(v.rows) - 1, n, dtype=int).tolist()
            replays[name] = [pixels(repo, i, observer, models, times) for i in ids]
        print(name, flush=True)
    data = dict(
        format="lean-comparison-1",
        pilot=a.pilot,
        test=a.test,
        inputs=sources,
        models={k: m.key for k, m in models.items()},
        code=digest(Path(__file__).read_bytes()),
        results=scores,
        streaming=replays,
    )
    raw = canonical(data) + b"\n"
    if a.verify:
        if a.out.read_bytes() != raw:
            raise ValueError("changed comparison")
    else:
        seal(a.out, raw)
    print(digest(raw))
    if a.timing:
        result = {}
        for group, values in times.items():
            part = {k: bench.timing(v) for k, v in values.items()}
            for k in L.OPTIONS:
                delta = (np.array(values[k]) - np.array(values["full"])) / 1.0e6
                part[k]["median_difference_ms"] = float(np.median(delta))
                part[k]["faster"] = int((delta < 0).sum())
            result[group] = part
        seal(a.timing, canonical(dict(source=digest(raw), timing_ms=result)) + b"\n")


if __name__ == "__main__":
    main()
