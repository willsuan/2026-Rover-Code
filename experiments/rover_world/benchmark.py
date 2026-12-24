"""Compare all motion states and interleave end-to-end CPU prediction timings."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np

from rover_replay.records import canonical, digest, seal

from .dataset import Query, SOURCES, STEPS, load
from .native import Compact
from .predict import Model, rollout


def parity(model, engines, queries):
    """Test physical units and continuous angles, including the steps before t=2."""
    result = {}
    for name, q in queries.items():
        c = model.context[name]
        path, wheel = rollout(model.state, c.prepare(q))
        angular = wheel.astype(float) * c.nominal.scale
        diff = {}
        for tag, engine in engines.items():
            p, w = engine.rollout(name, q)
            if p.shape != path.shape or w.shape != wheel.shape:
                raise ValueError("motion output axes")
            delta = np.max(np.abs(p - path), axis=(0, 1))
            maxima = np.append(delta, np.max(np.abs(w - angular)))
            if (
                not np.isfinite(maxima).all()
                or max(maxima[:3]) > 8e-6
                or maxima[3] > 2e-5
            ):
                raise ValueError(f"native discrepancy in {name}, {tag}: {maxima}")
            diff[tag] = dict(
                x_m=float(delta[0]),
                y_m=float(delta[1]),
                yaw_rad=float(delta[2]),
                wheel_radps=float(maxima[3]),
            )
        result[name] = dict(windows=len(path), steps=path.shape[1], maxima=diff)
    return result


def summarize(ns):
    p50, p95, p99 = np.percentile(ns, [50, 95, 99]) * 1e-6
    return dict(p50_ms=p50, p95_ms=p95, p99_ms=p99, maximum_ms=ns.max() * 1e-6)


def measure(engines, queries, *, repeats, seed, sizes):
    """One batch per clock interval. Time input validation, copies and both outputs."""
    rng = np.random.default_rng(seed)
    tags = list(engines)
    domains = list(queries)
    durations = np.empty((len(sizes), repeats, len(tags)), dtype=np.int64)
    order = np.empty_like(durations)
    for i, count in enumerate(sizes):
        for rep in range(-2 * len(domains), repeats):
            name = domains[rep % len(domains)]
            q = queries[name]
            idx = rng.integers(len(q.initial), size=count)
            batch = Query(q.commands[idx], q.initial[idx])
            turn = rng.permutation(len(tags))
            for col in turn:
                engine = engines[tags[col]]
                start = perf_counter_ns()
                poses = engine.predict(name, batch)
                elapsed = perf_counter_ns() - start
                if poses.shape != (count, STEPS, 3) or not np.isfinite(poses).all():
                    raise ValueError("incomplete timed prediction")
                del poses
                if rep >= 0:
                    durations[i, rep, col] = elapsed
            if rep >= 0:
                order[i, rep] = turn
    return durations, order


def run(folder, student, output, *, repeats, seed=1101):
    model = Model.load(student)
    queries = {k: load(folder, k).query for k in SOURCES}
    native = dict(standard=Compact(model), rational=Compact(model, rational=True))
    comparison = parity(model, native, queries)
    engines = dict(numpy=model, **native)
    sizes = (1, 16, 64, 256)
    durations, order = measure(
        engines, queries, repeats=repeats, seed=seed, sizes=sizes
    )
    summary = {
        str(size): {
            name: {
                **summarize(elapsed[:, j]),
                "median_speedup_vs_numpy": float(
                    np.median(elapsed[:, 0] / elapsed[:, j])
                ),
            }
            for j, name in enumerate(engines)
        }
        for size, elapsed in zip(sizes, durations, strict=True)
    }
    buf = io.BytesIO()
    np.savez(
        buf,
        batch=sizes,
        engines=list(engines),
        domains=list(queries),
        nanoseconds=durations,
        order=order,
    )
    raw = buf.getvalue()
    report = dict(
        scope="offline-host-wall-clock",
        identity=model.identity,
        machine=platform.machine(),
        python=platform.python_version(),
        operating_system=platform.system(),
        numpy=np.__version__,
        comparisons=comparison,
        summary=summary,
        trials_sha256=digest(raw),
        repeats=repeats,
        seed=seed,
        warmup_batches=2 * len(queries),
    )
    output.mkdir(exist_ok=False, parents=True)
    seal(output / "trials.npz", raw)
    seal(output / "benchmark.json", canonical(report) + b"\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=360)
    a = p.parse_args()
    if a.repeats % len(SOURCES) or not 60 <= a.repeats <= 30000:
        p.error("use 60 to 30000 trials in multiples of six")
    report = run(a.tables, a.model, a.output, repeats=a.repeats)
    print(canonical(report["summary"]).decode())


if __name__ == "__main__":
    main()
