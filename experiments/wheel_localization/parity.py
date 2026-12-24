"""Compare the independent streaming observer with batched, calibrated inputs."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from rover_replay import local_motion as L
from rover_replay.records import canonical, digest, parse, seal
from rover_dynamics.episodes import MATCHED
from rover_dynamics.scores import distribution
from . import signals as S, model as M, tapes as T, export


def replay(x, model, *, measure=None):
    fit = model(x)
    path = fit.track(x)
    n, t = x.omega.shape
    results = np.empty((n, t, 7))
    for i in range(n):
        reader = L.Reader(x.mode)
        for j, (u, w, g) in enumerate(
            zip(x.u[i].tolist(), x.wheels[i].tolist(), x.omega[i].tolist(), strict=True)
        ):
            u, w = tuple(u), tuple(w)
            start = perf_counter_ns() if measure is not None else None
            z = reader.feed(u, w, g)
            if measure is not None:
                measure.append(perf_counter_ns() - start)
            results[i, j] = (
                z.forward,
                z.lateral,
                z.turn,
                z.spread,
                z.pose.x,
                z.pose.y,
                z.pose.yaw,
            )
    expected = np.concatenate(
        [fit.velocity, x.omega[..., None], fit.spread[..., None], path], axis=-1
    )
    errors = abs(results - expected).max(axis=(0, 1))
    if not np.isfinite(errors).all() or errors[2] != 0 or np.max(errors) > 1e-5:
        raise ValueError(f"stepwise motion disagreement {errors}")
    return dict(n=n, t=t, errors=errors.tolist(), key=digest(results.tobytes()))


def check(model, folder, progress=None):
    if digest(export.package(model)) != L.PROFILE:
        raise ValueError("different streaming parameters")
    results = {}
    for part in ("test", *MATCHED):
        tape = T.read(folder, part, T.FRESH, 2048 if part == "test" else 1024)
        values = {}
        for k in S.MODES:
            values[k] = replay(S.Evidence.select(tape.raw, k), model)
            if progress is not None:
                progress(part, k, values[k]["errors"])
        results[part] = dict(source=tape.key, modes=values)
    return dict(
        scope="synthetic",
        format="wheel-stepwise-1",
        profile=L.PROFILE,
        code={
            p.name: digest(p.read_bytes()) for p in (Path(__file__), Path(L.__file__))
        },
        parts=results,
    )


def timing(model, folder, path, verify):
    tape = T.read(folder, "test", T.FRESH, 2048)
    report = {}
    for k in S.MODES:
        x = S.Evidence.select(tape.raw[:100], k)
        if verify:
            record = parse(path.read_bytes())
            ns = record["modes"][k]["ns"]
            result = replay(x, model)
        else:
            ns = []
            replay(S.Evidence.select(tape.raw[-5:], k), model)
            result = replay(x, model, measure=ns)
        if len(ns) != 5000 or not all(type(j) is int and j > 0 for j in ns):
            raise ValueError("timing samples")
        report[k] = dict(ns=ns, scores=result, us=distribution(np.array(ns) / 1e3))
    return dict(
        format="local-motion-latency-1",
        profile=L.PROFILE,
        source=tape.key,
        scope="synthetic",
        modes=report,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("models", "fresh", "report"):
        p.add_argument(key, type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--timing", action="store_true")
    a = p.parse_args()
    model = M.Model.load(a.models, "mixed")
    if digest(export.package(model)) != L.PROFILE:
        raise ValueError("different streaming parameters")
    if a.timing:
        values = timing(model, a.fresh, a.report, a.verify)
    else:
        values = check(
            model, a.fresh, lambda p, k, e: print(p, k, "%.3g" % max(e), flush=True)
        )
    raw = canonical(values) + b"\n"
    if a.verify:
        if a.report.read_bytes() != raw:
            raise ValueError("changed stepwise reader results")
    else:
        seal(a.report, raw)
    print(digest(raw))


if __name__ == "__main__":
    main()
