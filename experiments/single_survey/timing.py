"""Randomized paired timings from the decoded disparity to the two output masks."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from hazard_map import blocks, corpus
from rover_replay.records import canonical, digest, parse, seal, natural

from . import parity, runtime

SEED = 773617


def examples(folder, part, count, seed):
    doc, entries, key = corpus.catalog(folder, part)
    if doc["seed"] != seed or doc["groups"] < count:
        raise ValueError("survey timing inputs")
    data = []
    for e in entries:
        block = blocks.load(folder / part / e["name"], e, corpus.check)
        data.extend(frame[0].copy() for frame in block["frames"][: count - len(data)])
        if len(data) == count:
            break
    return key, data


def run(methods, frames):
    rng = np.random.default_rng(SEED)
    keys = sorted(methods)
    rows = []
    for image in frames:
        order = rng.permutation(keys).tolist()
        answers = {}
        elapsed = {}
        for name in order:
            f = methods[name]
            start = perf_counter_ns()
            obs = f(image)
            elapsed[name] = perf_counter_ns() - start
            answers[name] = obs
        if not all(
            np.array_equal(v[1], answers["single"][1]) for v in answers.values()
        ):
            raise ValueError("measured mask differs during timing")
        hashes = {name: digest(np.stack(answers[name]).tobytes()) for name in keys}
        rows.append(
            dict(image=digest(image.tobytes()), order=order, ns=elapsed, outputs=hashes)
        )
    return rows


def summarize(rows, names, n):
    if len(rows) != n or not n:
        raise ValueError("timing count")
    rng = np.random.default_rng(SEED)
    for row in rows:
        if (
            set(row["ns"]) != set(names)
            or set(row["outputs"]) != set(names)
            or row["order"] != rng.permutation(sorted(names)).tolist()
            or any(len(x) != 64 for x in [row["image"], *row["outputs"].values()])
        ):
            raise ValueError("incomplete paired recording")
        for value in row["ns"].values():
            natural(value, 1)
    times = {k: np.asarray([row["ns"][k] for row in rows]) / 1e6 for k in names}
    report = {}
    for name, v in times.items():
        source = name.split("_")[0]
        report[name] = dict(
            median_ms=float(np.median(v)),
            p95_ms=float(np.percentile(v, 95)),
            maximum_ms=float(np.max(v)),
            median_speedup=float(np.median(times[source] / v)),
            changed=sum(r["outputs"][name] != r["outputs"][source] for r in rows),
        )
    return report


def bench(warm, source, folder, compiled, out, *, pilot=False, verify=False):
    m = runtime.Methods(folder, compiled, pilot)
    n = 12 if pilot else 256
    warm_key, a = examples(warm, "dev", 16, 903127 if pilot else 386127)
    test_key, b = examples(source, "test", n, 903127 if pilot else 773091)
    if verify:
        rows = parse(out.read_bytes())["rows"]
    else:
        run(m.methods, a)
        rows = run(m.methods, b)
    summary = summarize(rows, sorted(m.methods), n)
    if [row["image"] for row in rows] != [digest(v.tobytes()) for v in b]:
        raise ValueError("timing source mismatch")
    doc = dict(
        format="one-depth-latency-1",
        scope="synthetic",
        pilot=pilot,
        n=n,
        warmup=len(a),
        seed=SEED,
        warm=warm_key,
        source=test_key,
        selection=m.key,
        graphs=m.graph_id,
        code={**parity.code(), "timing": digest(Path(__file__).read_bytes())},
        machine=platform.machine(),
        numpy=np.__version__,
        opencv=cv2.__version__,
        threads=cv2.getNumThreads(),
        outputs=digest(canonical([r["outputs"] for r in rows])),
        summary=summary,
        rows=rows,
    )
    raw = canonical(doc) + b"\n"
    if verify:
        if out.read_bytes() != raw:
            raise ValueError("changed survey timing")
    else:
        seal(out, raw)
    return digest(raw), doc["outputs"]


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("warm", "source", "folder", "compiled", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(*bench(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
