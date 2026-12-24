"""Pair per-camera latencies. Retain slow observations and complete outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2
import numpy as np
from rover_replay.records import canonical, digest, natural, parse, seal

from . import measure, parity, runtime

SEED = 826681
RUNS = {
    "match": None,
    **{
        arm + "_" + mode: (arm, mode)
        for arm in runtime.METHODS
        for mode in ("reference", "checked")
    },
}


def row(m, image, order, previous=None):
    elapsed = {}
    results = {}
    for k in order:
        mode = RUNS[k]
        begin = perf_counter_ns()
        result = (
            measure.disparity(image) if mode is None else m.run(mode[0], image, mode[1])
        )
        ns = perf_counter_ns() - begin
        elapsed[k] = ns if previous is None else natural(previous["ns"][k], 1)
        results[k] = result
    outputs = {"match": digest(results.pop("match").tobytes())}
    support = results["single_reference"]
    for k, r in results.items():
        if (
            not np.array_equal(support.measured, r.measured)
            or support.reason != r.reason
        ):
            raise ValueError("changed stereo observation")
        outputs[k] = digest(
            np.stack([r.raised, r.measured]).tobytes() + canonical(r.reason)
        )
    for arm in runtime.METHODS:
        if outputs[arm + "_reference"] != outputs[arm + "_checked"]:
            raise ValueError("different decisions in timing")
    return dict(
        image=digest(image.tobytes()),
        order=order,
        ns=elapsed,
        outputs=outputs,
        fallback=sorted(k for k, v in results.items() if v.rechecked),
    )


def measure_rows(m, images, saved=None):
    rng = np.random.default_rng(SEED)
    return [
        row(m, image, rng.permutation(sorted(RUNS)).tolist(), prior)
        for image, prior in zip(
            images, ([None] * len(images) if saved is None else saved), strict=True
        )
    ]


def stats(rows):
    if not rows:
        raise ValueError("empty timing")
    times = {k: np.array([natural(r["ns"][k], 1) for r in rows]) / 1e6 for k in RUNS}
    return {
        k: dict(
            median_ms=float(np.median(v)),
            p95_ms=float(np.quantile(v, 0.95)),
            maximum_ms=float(v.max()),
            fallback=sum(k in r["fallback"] for r in rows),
            paired_speedup=float(
                np.median(times[k.replace("_checked", "_reference")] / v)
            ),
        )
        for k, v in times.items()
    }


def run(source, folder, compiled, out, *, pilot=False, verify=False):
    m = runtime.Pipeline(folder, compiled, pilot)
    n = 12 if pilot else 256
    warm_key, warm = parity.frames(source, "dev", pilot, 16)
    test_key, test = parity.frames(source, "test", pilot, n)
    pre, images = list(warm), list(test)
    if len(images) != n or len(pre) != 16:
        raise ValueError("incomplete sample")
    previous = None
    if verify:
        previous = parse(out.read_bytes())["rows"]
        if not isinstance(previous, list) or any(
            not isinstance(r, dict) for r in previous
        ):
            raise ValueError("timing entries")
    else:
        measure_rows(m, pre)
    rows = measure_rows(m, images, previous)
    doc = dict(
        format="stereo-timing-1",
        scope="synthetic",
        pilot=pilot,
        machine=platform.machine(),
        numpy=np.__version__,
        opencv=cv2.__version__,
        source=test_key,
        warm=warm_key,
        n=n,
        order=SEED,
        selection=m.key,
        graphs=m.graph_id,
        code=dict(parity.code(), timer=digest(Path(__file__).read_bytes())),
        rows=rows,
        summary=stats(rows),
        outputs=digest(canonical([r["outputs"] for r in rows])),
    )
    raw = canonical(doc) + b"\n"
    if verify:
        if out.read_bytes() != raw:
            raise ValueError("changed stereo timing or decision")
    else:
        seal(out, raw)
    return digest(raw)


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "folder", "compiled", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
