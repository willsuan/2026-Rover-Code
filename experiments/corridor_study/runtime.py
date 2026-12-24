"""Pair departure planner timings and check numerical decisions on development data."""

from __future__ import annotations
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import io
import platform
from time import perf_counter_ns
import cv2
import numpy as np

from hazard_map import dataset, predict
from rover_replay.records import canonical, digest, natural, parse, seal
from rover_dynamics.scores import distribution
from terrain_forecast.preview import Preview
from trajectory_study.route import Route
from . import choice, paths, surface

SETTINGS = choice.Settings(reserve=0.05, speed=0.915, levels=2, reward=9.0)
ARMS = ("reference", "pruned", "native")
SEED = 713693


def inputs(cache, weights, count):
    model = predict.Model.load(weights)
    d = dataset.read(cache, "dev", baselines=True)
    if model.meta["dev"] != d.identity or len(d.height) < count:
        raise ValueError("development cache mismatch or sample count")
    rng = np.random.default_rng(SEED)
    for ix in range(count):
        preview = Preview(
            d.fused[ix], None, 0, "" if d.observed[ix] else "insufficient_ground"
        )
        mask = model.batch(d.features[ix : ix + 1], d.observed[ix : ix + 1]).raised[0]
        route = Route(
            rng.uniform(2.7, 3.15), rng.uniform(-0.43, 0.43), rng.uniform(-0.165, 0.165)
        )
        pose = rng.normal(size=3) * np.array([0.01, 0.01, 0.006])
        yield route, pose, preview, mask


def equivalent(a, b):
    # Checking the requested route first may reduce the number of scored alternatives.
    if (
        a.reason != b.reason
        or a.knots != b.knots
        or a.held != b.held
        or a.raised != b.raised
        or a.support != b.support
        or a.demand != b.demand
        or type(a.command) is not type(b.command)
    ):
        return False
    for name in ("original_gap", "chosen_gap"):
        x, y = getattr(a, name), getattr(b, name)
        if x != y and (x is None or y is None or abs(x - y) > 1e-6):
            return False
    if isinstance(a.command, paths.Scheduled):
        return np.array_equal(a.command.poses, b.command.poses) and np.array_equal(
            a.command.feedforward, b.command.feedforward
        )
    return a.command == b.command


def sample(cases):
    cfg = (
        SETTINGS,
        replace(SETTINGS, check_first=True),
        replace(SETTINGS, check_first=True, native=True),
    )
    records = []
    signatures = []
    for index, (route, pose, preview, mask) in enumerate(cases):

        def run(k):
            return choice.resolve("detour", route, pose, preview, cfg[k], contour=mask)

        if index == 0:
            for k in range(3):
                run(k)
        decisions = [None] * 3
        times = [0] * 3
        # Rotate treatment order to reduce systematic cache and load bias.
        for j in range(3):
            k = (j + index) % 3
            start = perf_counter_ns()
            decisions[k] = run(k)
            times[k] = perf_counter_ns() - start
        ref = decisions[0]
        if not all(equivalent(ref, other) for other in decisions[1:]):
            raise ValueError(f"route mismatch in development scene {index}")
        records.append(
            [*times, ref.held, ref.changed, ref.candidates, decisions[2].candidates]
        )
        signatures.append([ref.reason, ref.knots, ref.demand, ref.raised])
    return np.array(records, dtype=np.int64), digest(canonical(signatures))


def summarize(samples):
    if (
        samples.ndim != 2
        or samples.shape[1] != 7
        or samples.dtype != np.int64
        or not len(samples)
        or (samples[:, :3] <= 0).any()
        or not np.isin(samples[:, 3:5], (0, 1)).all()
        or (samples[:, 3:5].sum(1) > 1).any()
        or (samples[:, 5:] < 0).any()
        or (samples[:, 6] > samples[:, 5]).any()
    ):
        raise ValueError("route timing values")
    ms = samples[:, :3] / 1e6
    held = samples[:, 3] > 0
    rerouted = samples[:, 4] > 0

    def describe(mask):
        if not mask.any():
            return None
        t = ms[mask]
        return dict(
            n=len(t),
            milliseconds={k: distribution(t[:, i]) for i, k in enumerate(ARMS)},
            paired_speedup=distribution(t[:, 0] / t[:, 2]),
            median_ratio=float(np.median(t[:, 0]) / np.median(t[:, 2])),
        )

    return dict(
        all=describe(np.ones(len(ms), bool)),
        held=describe(held),
        rerouted=describe(rerouted),
        retained=describe(~(held | rerouted)),
    )


def benchmark(cache, weights, out, *, count, verify=False):
    import _corridor_sweep

    cv2.setNumThreads(1)
    natural(count, 1, 1024)
    samples, signature = sample(inputs(cache, weights, count))
    destination = out / "durations.npy"
    if verify:
        meta = parse((out / "timing.json").read_bytes())
        if meta["signature"] != signature:
            raise ValueError("changed development decisions")
        blob = destination.read_bytes()
        previous = np.load(io.BytesIO(blob), allow_pickle=False)
        if not np.array_equal(previous[:, 3:], samples[:, 3:]):
            raise ValueError("changed path counts")
        samples = previous
    else:
        buf = io.BytesIO()
        np.save(buf, samples, allow_pickle=False)
        blob = buf.getvalue()
        seal(destination, blob)
    files = [Path(m.__file__) for m in (paths, surface, choice)]
    files.extend([Path(__file__), Path(_corridor_sweep.__file__)])
    raw = (
        canonical(
            dict(
                format="planning-latency-1",
                scope="simulated-development",
                seed=SEED,
                settings=asdict(SETTINGS),
                numpy=np.__version__,
                opencv=cv2.__version__,
                machine=platform.machine(),
                system=platform.system(),
                python=platform.python_version(),
                model=predict.Model.load(weights).identity,
                code={v.name: digest(v.read_bytes()) for v in files},
                signature=signature,
                archive=digest(blob),
                results=summarize(samples),
            )
        )
        + b"\n"
    )
    if verify:
        if (out / "timing.json").read_bytes() != raw:
            raise ValueError("changed runtime analysis")
    else:
        seal(out / "timing.json", raw)
    return digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "weights", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--count", type=int, default=1024)
    p.add_argument("--verify", action="store_true")
    print(benchmark(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
