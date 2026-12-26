"""Numerical parity of the offline CPU reader on frozen development inputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from rover_replay.records import canonical, digest
from . import assessment as a
from . import cache, corpus, fit, forecast, portable


def compare(first, second, support):
    n = len(support)
    first.check(n)
    second.check(n)
    diff = {
        key: float(abs(v.astype(float) - getattr(second, key)).max())
        for key, v in vars(first).items()
        if v is not None
    }
    decisions = {}
    for method, value in first.ranks().items():
        other = second.ranks()[method]
        i, j = (a.decide(v, support) for v in (value, other))
        changed = i != j
        # A changed ranking can have negligible cost. Record it even then.
        delta = other[changed]
        excess = 0.0
        if len(delta):
            ids = np.arange(len(delta))
            excess = float(np.max(delta[ids, i[changed]] - delta[ids, j[changed]]))
        decisions[method] = dict(
            changed=int(changed.sum()), requests=int(i.size), max_cost=excess
        )
    return dict(max_abs=diff, selection=decisions)


def portable_batch(predictor, rows):
    sequence = []
    for i in range(len(rows["plans"])):
        sample = {key: v[i] for key, v in rows.items()}
        portable.check_menu(sample["plans"])
        sequence.append(predictor.forward(sample))
    return a.Forecast(
        **{
            k: np.concatenate([getattr(r, k) for r in sequence])
            for k, v in vars(sequence[0]).items()
            if v is not None
        }
    )


def measure(root, models, fault):
    names = (
        ("no_wheels",)
        if fault == "no_wheels"
        else tuple(k for k in portable.FAMILY if k != "no_wheels")
    )
    p = forecast.panel(root, "dev", fault)
    rows, identity = cache.read(root / "source", root / "observations", "dev", fault)
    if identity != p.data.hashes["observations"]:
        raise ValueError("unaligned observations")
    native, ids, _ = forecast.run_models(
        p, models, names, pinned={k: portable.source_id(k) for k in names}
    )
    cpu = {
        name: portable_batch(portable.Predictor.load(models, name), rows)
        for name in names
    }
    if "ensemble" in native:
        cpu["ensemble"] = a.ensemble([cpu[k] for k in fit.ENSEMBLE])
    comparison = {k: compare(cpu[k], native[k], p.support) for k in native}
    return dict(
        development=p.data.hashes, groups=len(p.data), models=ids, agreement=comparison
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    fit.configure("cpu")
    report = {k: measure(args.root, args.models, k) for k in cache.FAULTS}
    blob = canonical(report)
    corpus.write_once(args.out, blob, args.verify)
    print(digest(blob))


if __name__ == "__main__":
    main()
