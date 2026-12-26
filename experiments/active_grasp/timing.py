"""Host CPU and wall cost for a decoded, validated stationary review."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import cv2 as cv
import numpy as np

from grasp_revisit import recording as R
from near_surface import sites
from rover_replay.records import canonical, digest, seal
from . import archive, bundles, calibrate, color, confirm, policy

METHODS = ("reference", "baseline", "guarded", "corroborated")
ORDER = tuple(itertools.permutations(METHODS))


def timed(item, b, order, thresholds):
    spec, rgb, z = calibrate.unpack(item)

    def reference():
        return sites.inspect(spec, rgb, z, *b.readers).decisions["color_search"]

    def baseline():
        record = R.prepare(spec, rgb, z)
        return color.search(record, rgb, z, b.readers).decision

    def guarded():
        return policy.inspect(
            spec, rgb, z, b.readers, b.model, b.limits, only="guarded"
        )

    def corroborated():
        return confirm.single(spec, rgb, z, b, thresholds)[0]

    calls = dict(
        reference=reference,
        baseline=baseline,
        guarded=guarded,
        corroborated=corroborated,
    )
    output = {}
    cpu_ms = {}
    wall_ms = {}
    for k in order:
        wall = perf_counter_ns()
        cpu = process_time_ns()
        output[k] = calls[k]()
        cpu_ms[k] = (process_time_ns() - cpu) / 1e6
        wall_ms[k] = (perf_counter_ns() - wall) / 1e6
    old = output["baseline"]
    if output["corroborated"]["guarded"] != output["guarded"].decisions["guarded"]:
        raise ValueError("different guard on timed veto")
    if output["reference"] != old or output["guarded"].decisions["baseline"] != old:
        raise ValueError("timed reader differs")
    return dict(
        seed=item.seed,
        capture=digest(canonical(spec)),
        order=order,
        frames=old.frames,
        stage=output["guarded"].stage,
        cpu_ms=cpu_ms,
        wall_ms=wall_ms,
    )


def statistics(rows):
    def quantile(x):
        p50, p95 = np.quantile(x, [0.5, 0.95])
        return dict(p50=float(p50), p95=float(p95))

    def distribution(which):
        return {k: quantile([r[which][k] for r in rows]) for k in ORDER[0]}

    return dict(
        n=len(rows),
        cpu_ms=distribution("cpu_ms"),
        wall_ms=distribution("wall_ms"),
        paired_increment_cpu_ms=quantile(
            [r["cpu_ms"]["guarded"] - r["cpu_ms"]["baseline"] for r in rows]
        ),
    )


def run(path):
    thresholds, key = confirm.limits(path)
    b = bundles.load()
    # Disable parallel regions after initializing the existing ONNX
    # readers. GCD reports the host CPU count on a positive request.
    cv.setNumThreads(0)
    if cv.getNumThreads() != 1:
        raise ValueError("expected one OpenCV thread")
    for part in ("small0", "mixed", "negative"):
        timed(archive.fixture(part, 0, pilot=True), b, ORDER[0], thresholds)
    rows = []
    for part, n in (("small0", 30), ("mixed", 30), ("negative", 12)):
        for i in range(n):
            item = archive.fixture(part, i)
            rows.append(timed(item, b, ORDER[len(rows) % len(ORDER)], thresholds))
        print(part, n, flush=True)
    if cv.getNumThreads() != 1:
        raise ValueError("changed OpenCV threads")
    return dict(
        format="stationary-grip-host-timing-v1",
        scope="synthetic",
        readers=bundles.KEY,
        thresholds=key,
        opencv=cv.__version__,
        numpy=np.__version__,
        five=statistics([r for r in rows if r["frames"] == 5]),
        nine=statistics([r for r in rows if r["frames"] == 9]),
        rows=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("thresholds", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    doc = run(args.thresholds)
    seal(args.output, canonical(doc) + b"\n")
    print(doc["five"], doc["nine"])


if __name__ == "__main__":
    main()
