"""Measure one complete, synchronous observer call on each ranked stereo image."""

from __future__ import annotations

import argparse
import io
import os
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np

from rover_dynamics.observations import History
from rover_dynamics.predict import Model as Motion
from rover_replay.records import canonical, digest, parse, seal

from .corpus import catalog, groups
from .decisions import cost, choose
from .native import Native
from .observer import Linear, Observer, NumPy
from .predict import Model as Wheel

THREADS = (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
)
ARMS = (
    "motion",
    "numpy_grid",
    "native_grid",
    "numpy_linear",
    "native_linear",
    "numpy_network",
    "native_network",
)
PAIRS = ((1, 2), (3, 4), (5, 6))
WARMUP = 12


def timed(motion, linear, net, native, history, frame, plans, rng):
    """Keep randomization, disk reads and numerical comparisons outside the timer."""

    def observer(backend, engine):
        a = Observer.capture(motion, history, frame, backend=backend).forecast(
            plans, engine
        )
        return a.path, a.support, choose(cost(a.path[:, -1]))

    def baseline():
        path = motion.condition(history).predict(plans).path
        return path, choose(cost(path[:, -1]))

    jobs = [
        baseline,
        lambda: NumPy.project(frame),
        lambda: native.project(frame),
        lambda: observer(NumPy, linear),
        lambda: observer(native, linear),
        lambda: observer(NumPy, net),
        lambda: observer(native, net),
    ]
    elapsed = np.empty(len(ARMS), np.int64)
    values = [None] * len(ARMS)
    order = rng.permutation(len(ARMS))
    for idx in order:
        run = jobs[idx]
        before = perf_counter_ns()
        value = run()
        elapsed[idx] = perf_counter_ns() - before
        values[idx] = value
    if (
        values[1].reason != values[2].reason
        or values[1].points != values[2].points
        or not np.array_equal(values[1].field[1] > 0, values[2].field[1] > 0)
    ):
        raise ValueError("inconsistent projection")
    delta = [float(abs(values[1].field - values[2].field).max())]
    for before, after in PAIRS[1:]:
        p, s, c = values[before]
        q, t, d = values[after]
        if not np.array_equal(s, t) or not np.array_equal(c, d):
            raise ValueError("different tire support or candidate choice")
        delta.append(float(abs(p - q).max()))
    if (
        not np.isfinite(delta).all()
        or max(delta) > 1e-6
        or not np.isfinite(values[0][0]).all()
    ):
        raise ValueError("invalid timed prediction")
    return elapsed, order, delta


def measure(corpus, split, motion, linear, network, *, seed=751):
    native = Native()
    rng = np.random.default_rng(seed)
    rows = []
    for batch in groups(corpus, split):
        h = History(batch["past"], batch["encoder"], batch["gyro"])
        for i, plans in enumerate(batch["plans"]):
            history = h.take(slice(i, i + 1))
            for frame in batch["disparity"][i]:
                args = (motion, linear, network, native, history, frame, plans, rng)
                if not rows:
                    for _ in range(WARMUP):
                        timed(*args)
                rows.append(timed(*args))
    return tuple(np.asarray(a) for a in zip(*rows, strict=True))


def summary(duration, order, delta, count, seed):
    expected = (count, len(ARMS))
    if (
        duration.shape != expected
        or order.shape != expected
        or duration.dtype != np.int64
        or order.dtype != np.int64
        or delta.shape != (count, len(PAIRS))
        or not np.isfinite(delta).all()
        or (duration <= 0).any()
        or not (0 <= delta.min() <= delta.max() <= 1e-6)
    ):
        raise ValueError("timing table")
    rng = np.random.default_rng(seed)
    for i in range(-WARMUP, count):
        perm = rng.permutation(len(ARMS))
        if i >= 0 and not np.array_equal(order[i], perm):
            raise ValueError("order does not match timing seed")
    values = {}
    for idx, name in enumerate(ARMS):
        median, p95, p99, maximum = (
            np.percentile(duration[:, idx], [50, 95, 99, 100]) * 1e-6
        )
        values[name] = dict(
            p50_ms=float(median),
            p95_ms=float(p95),
            p99_ms=float(p99),
            maximum_ms=float(maximum),
        )
    for j, (a, b) in enumerate(PAIRS):
        values[ARMS[b]].update(
            median_paired_speedup=float(np.median(duration[:, a] / duration[:, b])),
            maximum_absolute_difference=float(delta[:, j].max()),
        )
    return values


def verify(folder):
    root = Path(folder)
    meta = parse((root / "report.json").read_bytes())
    archive = (root / "trials.npz").read_bytes()
    if (
        meta["scope"] != "offline-seven-plan-host"
        or meta["archive"] != digest(archive)
        or meta["warmup"] != WARMUP
        or meta["arms"] != list(ARMS)
    ):
        raise ValueError("timing manifest")
    with np.load(io.BytesIO(archive), allow_pickle=False) as f:
        stats = summary(
            f["nanoseconds"],
            f["order"],
            f["maximum_error"],
            meta["images"],
            meta["seed"],
        )
    if stats != meta["summary"]:
        raise ValueError("changed timing summary")
    return meta


def run(corpus, motion, linear, wheel, split, output, *, seed=751):
    if split not in ("ranking", "combined"):
        raise ValueError("ranked scenes only")
    model = Motion.load(motion)
    ridge = Linear.load(linear, base_model=model.identity)
    net = Wheel.load(wheel, base_model=model.identity)
    if not (net.vision and ridge.rule.vision):
        raise ValueError("camera-enabled arms required")
    spec, _, source = catalog(corpus, split)
    n = 3 * spec["groups"]
    duration, order, delta = measure(corpus, split, model, ridge, net, seed=seed)
    stats = summary(duration, order, delta, n, seed)
    raw = io.BytesIO()
    np.savez(raw, nanoseconds=duration, order=order, maximum_error=delta)
    blob = raw.getvalue()
    manifest = dict(
        scope="offline-seven-plan-host",
        images=n,
        split=split,
        corpus=source,
        motion=model.identity,
        linear=ridge.identity,
        network=net.identity,
        arms=list(ARMS),
        plans=spec["plans"],
        warmup=WARMUP,
        seed=seed,
        machine=platform.machine(),
        system=platform.system(),
        numpy=np.__version__,
        python=platform.python_version(),
        thread_settings={k: os.getenv(k) for k in THREADS},
        summary=stats,
        archive=digest(blob),
    )
    output = Path(output)
    output.mkdir(exist_ok=False, parents=True)
    seal(output / "trials.npz", blob)
    seal(output / "report.json", canonical(manifest) + b"\n")
    return verify(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    record = modes.add_parser("measure")
    for name in ("corpus", "motion", "linear", "wheel", "output"):
        record.add_argument(name, type=Path)
    record.add_argument("--split", choices=["ranking", "combined"], default="ranking")
    audit = modes.add_parser("verify")
    audit.add_argument("output", type=Path)
    a = p.parse_args()
    if a.mode == "verify":
        result = verify(a.output)
    else:
        result = run(a.corpus, a.motion, a.linear, a.wheel, a.split, a.output)
    print(canonical(result["summary"]).decode())


if __name__ == "__main__":
    main()
