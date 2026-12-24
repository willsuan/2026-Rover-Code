"""Time a decision's response work on common pre-generated batches."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter_ns
import numpy as np

from rover_replay.records import canonical, digest, natural, parse, seal
from response_study import catalog
from . import cache, experts, predict

TRIALS = ("previous", "hybrid", "duo", "shared")
BATCH = (21, 3, 21, 3)
SEED = 295137


def inputs(root, n):
    d = catalog.read(root, "combined")
    q = cache.observed(d.query, cache.SPLITS["tune"][2], "clean")
    if len(q.plan) < n:
        raise ValueError("insufficient timing queries")
    rng = np.random.default_rng(SEED)
    for i in range(n):
        # Match the optimizer's predicted horizon and call sizes. Timings
        # exclude its residuals, proposal generation and physics solver.
        u = q.plan[i, :20]
        batch = [
            np.clip(u + rng.normal(0, 0.05, (k, 20, 2)), -0.95, 0.95).astype("f4")
            for k in BATCH
        ]
        yield q.history.take(slice(i, i + 1)), batch


def measure(model, h, batch):
    start = perf_counter_ns()
    local = model.condition(h)
    ready = perf_counter_ns()
    paths = [local.predict(u).path for u in batch]
    end = perf_counter_ns()
    if any(
        x.shape != (k, 20, 3) or not np.isfinite(x).all()
        for k, x in zip(BATCH, paths, strict=True)
    ):
        raise ValueError("timed prediction")
    return [ready - start, end - ready], digest(np.concatenate(paths).tobytes())


def summarize(rows):
    def ms(x):
        x = x.astype(float) * 1e-6
        p = np.percentile(x, [50, 95, 99, 100])
        return dict(zip(("median", "p95", "p99", "maximum"), p.tolist()))

    readings = np.asarray(rows)
    if (
        readings.ndim != 3
        or readings.shape[1:] != (len(TRIALS), 2)
        or readings.dtype.kind != "i"
        or readings.min() <= 0
    ):
        raise ValueError("motion selection time samples")
    return {
        k: dict(prepare_ms=ms(a[:, 0]), predict_ms=ms(a[:, 1]), total_ms=ms(a.sum(1)))
        for k, a in zip(TRIALS, readings.transpose(1, 0, 2))
    }


def run(source, prior, response, selectors, out, *, count=384, verify=False):
    natural(count, 32, 512)
    if (
        parse((source / "combined" / "recipe.json").read_bytes())["seed"]
        != cache.SPLITS["tune"][0]
    ):
        raise ValueError("expected tuning data")
    bank = experts.load(prior, response, ("previous", "hybrid"))
    for k in TRIALS[2:]:
        bank[k] = predict.Model.load(selectors / k, prior, response)
    recipe = dict(
        format="motion-selection-timing-1",
        scope="synthetic",
        seed=SEED,
        count=count,
        models={k: v.identity for k, v in bank.items()},
        order=list(TRIALS),
        probes=list(BATCH),
        input=digest((source / "combined" / "manifest.json").read_bytes()),
        code=digest(Path(__file__).read_bytes()),
        numpy=np.__version__,
    )
    sample = list(inputs(source, count))
    for h, batch in sample[:8]:
        for key in TRIALS:
            measure(bank[key], h, batch)
    rows = []
    hashes = []
    for j, (h, batch) in enumerate(sample):
        timing = [None] * len(TRIALS)
        paths = timing.copy()
        for i in range(len(TRIALS)):
            index = (j + i) % len(TRIALS)
            timing[index], paths[index] = measure(bank[TRIALS[index]], h, batch)
        rows.append(timing)
        hashes.append(paths)
    if verify:
        rows = parse(out.read_bytes())["ns"]
        if len(rows) != count:
            raise ValueError("timing sample count")
    raw = (
        canonical(
            dict(recipe=recipe, ns=rows, hashes=hashes, statistics=summarize(rows))
        )
        + b"\n"
    )
    if verify:
        if out.read_bytes() != raw:
            raise ValueError("timing digest or decision changed")
    else:
        seal(out, raw)
    return digest(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "prior", "response", "selectors", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--count", type=int, default=384)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))
