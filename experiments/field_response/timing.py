"""Per-call CPU timings for DRIVE forecasts. No hardware interfaces."""

from __future__ import annotations
from pathlib import Path
from time import perf_counter_ns
import argparse
import platform
import sys

import numpy as np
from . import base as B, data as D, forecast as F


def duration(values):
    a = np.asarray(values) * 1.0e-6
    return dict(
        count=len(values),
        median_ms=float(np.median(a)),
        p95_ms=float(np.percentile(a, 95)),
        maximum_ms=float(a.max()),
    )


def measure(data, base, readers, vehicle, repeats=61):
    model, cfg, networks, hashes = F.load(base, readers, vehicle)
    s = F.Source.build(D.load(data, vehicle, "fit"), model, cfg, networks)
    layers = F.corrections(s, D.load(data, vehicle, "support"))
    q = D.load(data, vehicle, "dev").request
    rng = np.random.default_rng(8117)
    report = {}
    for n in (1, 48):
        query = q.take(slice(0, n))

        # Measure each call independently, including feature construction.
        def run(k):
            if k in F.METHODS:
                return s.one(k, query)
            layer = layers[k]
            return layer.apply(query, s.one(layer.method, query))

        labels = (*F.METHODS, "identified+24", "residual+24")
        expected = F.predict(s, layers, query)
        times = {k: [] for k in labels}
        for i in range(repeats + 3):
            for j in rng.permutation(len(labels)):
                k = labels[j]
                start = perf_counter_ns()
                result = run(k)
                elapsed = perf_counter_ns() - start
                if not np.array_equal(result, expected[k]):
                    raise ValueError("output differs from batch evaluator")
                if i >= 3:
                    times[k].append(elapsed)
        report[str(n)] = {k: duration(v) for k, v in times.items()}
    return dict(readers=hashes, batches=report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "base", "readers", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    profiles = {}
    for v in D.ROBOTS:
        profiles[v] = measure(args.data, args.base, args.readers, v)
        print(v, flush=True)
    doc = dict(
        format="field-response-timing-1",
        code=B.identity(sys.modules[__name__], F),
        machine=platform.machine(),
        system=platform.system(),
        python=platform.python_version(),
        numpy=str(np.__version__),
        measurements=profiles,
    )
    print(B.save(args.out, doc, False))


if __name__ == "__main__":
    main()
