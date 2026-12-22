"""Paired wall-clock timings on predecoded images with exact validity checks."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import platform
import time

import cv2 as cv
import numpy as np
from .archives import sha, SPLITS
from .compact import Compact
from .data import read
from .policy import network, POLICIES, screen


def stats(times):
    return {
        name: float(t)
        for name, t in zip(
            ("p50", "p95", "p99", "max"), np.percentile(times, [50, 95, 99, 100])
        )
    }


def check(a, b):
    known = np.isfinite(a.reliability)
    same_support = np.array_equal(known, np.isfinite(b.reliability))
    delta = float(np.abs(a.reliability[known] - b.reliability[known]).max(initial=0))
    if not (
        same_support
        and delta < 1e-5
        and np.array_equal(a.accepted, b.accepted)
        and np.array_equal(a.axial_m, b.axial_m, equal_nan=True)
    ):
        raise ValueError("different_stereo_outputs")
    return delta


def timed(images, key, model, settings):
    start = time.perf_counter_ns()
    result = screen(images, key, model, **settings)
    ns = time.perf_counter_ns() - start
    return result, ns


def summary(rows):
    out = {}
    for mode in POLICIES:
        batch = [r for r in rows if r["mode"] == mode]
        if not batch:
            continue
        data = {}
        reference = np.array([r["ns"]["reference"] for r in batch])
        for method in batch[0]["ns"]:
            latency = np.array([r["ns"][method] for r in batch])
            data[method] = dict(
                ms=stats(latency * 1e-6),
                median_paired_speedup=float(np.median(reference / latency)),
                faster=int((latency < reference).sum()),
                over50ms=int((latency > 50_000_000).sum()),
                worst_abs_delta=max(r["error"][method] for r in batch),
            )
        data["pairs"] = len(batch)
        data["tested_pixels"] = sum(r["eligible"] for r in batch)
        data["accepted"] = sum(r["accepted"] for r in batch)
        out[mode] = data
    return out


def benchmark(source, folder, repeats=3, seed=6842, strips=False):
    if not 1 <= repeats <= 20:
        raise ValueError("repeats")
    cv.setNumThreads(1)
    model = network(folder)
    net, meta = model
    if sha(source / "manifest.json") != meta["manifest"]:
        raise ValueError("dataset_mismatch")
    small = Compact(net)
    rows = []
    rng = np.random.default_rng(seed)
    names = [n for v in SPLITS.values() for n in v]
    cold = {}
    modes = ["block"] if strips else list(POLICIES)
    with ThreadPoolExecutor(max_workers=3 if strips else 1) as worker:
        variants = {
            "reference": {},
            "compact": dict(compact=small),
            "two": dict(compact=small, worker=worker),
        }
        if strips:
            variants["strips"] = dict(compact=small, worker=worker, strips=True)
        images, _ = read(source, names[0])
        for mode in modes:
            cold[mode] = {
                name: timed(images, mode, model, cfg)[1]
                for name, cfg in variants.items()
            }
        for i in range(repeats):
            for name in rng.permutation(names).tolist():
                images, _ = read(source, name)
                for key in rng.permutation(modes).tolist():
                    answers = {}
                    durations = {}
                    order = rng.permutation(list(variants)).tolist()
                    for choice in order:
                        answers[choice], durations[choice] = timed(
                            images, key, model, variants[choice]
                        )
                    ref = answers["reference"]
                    errors = {v: check(ref, answers[v]) for v in variants}
                    rows.append(
                        dict(
                            repeat=i,
                            scene=name,
                            mode=key,
                            order=order,
                            ns=durations,
                            error=errors,
                            width=images.camera.width,
                            height=images.camera.height,
                            eligible=int(np.isfinite(ref.reliability).sum()),
                            accepted=int(ref.accepted.sum()),
                        )
                    )
            print(i + 1, len(rows), flush=True)
    return dict(
        scope="offline-reciprocal-stereo-cpu",
        seed=seed,
        repeats=repeats,
        opencv=cv.__version__,
        threads_requested=1,
        threads_reported=cv.getNumThreads(),
        machine=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        model=meta["model"],
        manifest=meta["manifest"],
        initial_ns=cold,
        summary=summary(rows),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=6842)
    p.add_argument("--strips", action="store_true")
    a = p.parse_args()
    result = benchmark(a.source, a.model, a.repeats, a.seed, a.strips)
    with a.output.open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print(json.dumps(result["summary"], sort_keys=True))
