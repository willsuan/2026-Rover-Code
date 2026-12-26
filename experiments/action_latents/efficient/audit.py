"""Check all intermediate CPU inputs on every predeclared development fault."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest
from .. import cache, corpus, observe, portable
from . import inputs

DEV_SOURCE = "c2379e71fbb35acc1686584f98e29ec59e2fab31ce398e1833f2eb91b4626353"


def provenance():
    import _future_inputs
    import _stereo_preview

    folder = Path(__file__).parent
    return dict(
        numpy=np.__version__,
        native=digest(Path(_future_inputs.__file__).read_bytes()),
        projection=digest(Path(_stereo_preview.__file__).read_bytes()),
        code={
            name: digest((folder / name).read_bytes())
            for name in (
                "audit.py",
                "inputs.py",
                "features.cpp",
                "../observe.py",
                "../portable.py",
                "../cache.py",
            )
        },
        references=list(observe.REFERENCE),
    )


def readings(source, fault):
    cfg, entries, sig = corpus.catalog(source, "dev")
    if sig != DEV_SOURCE or cfg["groups"] != 1024:
        raise ValueError("expected the complete locked development inputs")
    keys = [k for k in corpus.OBS if k != "encoder" or fault != "no_wheels"]
    for entry in entries:
        group = cache.intervene(corpus.read(source, "dev", entry, keys=keys), fault)
        for i in range(entry["count"]):
            yield {k: v[i] for k, v in group.items()}


def identity(row):
    if set(row) != set(cache.LAYOUT):
        raise ValueError("altered field set")
    result = {}
    for key, (dt, shape) in cache.LAYOUT.items():
        x = row[key]
        if x.dtype != np.dtype(dt) or x.shape != shape or not np.isfinite(x).all():
            raise ValueError("invalid sensor field " + key)
        result[key] = digest(x.tobytes())
    return result


def measure(reference, optimized, sequence):
    state = sha256()
    changed = {}
    count = available = 0
    for i, obs in enumerate(sequence):
        portable.check(obs, portable.STAMP, wheels="encoder" in obs)
        a, b = (v.inspect(**obs) for v in (reference, optimized))
        pair = identity(a), identity(b)
        state.update(canonical(pair))
        for k in pair[0]:
            if pair[0][k] != pair[1][k]:
                rec = changed.setdefault(k, dict(first=i, rows=0, max_abs=0.0))
                rec["rows"] += 1
                delta = np.abs(a[k].astype(float) - b[k].astype(float))
                rec["max_abs"] = max(float(delta.max()), rec["max_abs"])
        count += 1
        available += int(a["support"].sum())
    if not count:
        raise ValueError("empty audit")
    return dict(
        groups=count, supported=available, bytes=state.hexdigest(), changed=changed
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    reference = observe.Reader.load(args.reference, native=True)
    optimized = inputs.Reader.load(args.reference)
    results = {}
    for fault in cache.FAULTS:
        summary = measure(reference, optimized, readings(args.source, fault))
        if summary["groups"] != 1024:
            raise ValueError("development count")
        print(fault, summary, flush=True)
        results[fault] = summary
    equal = all(not r["changed"] for r in results.values())
    data = canonical(
        dict(
            format="future-input-check-1",
            source=DEV_SOURCE,
            backend=provenance(),
            cases=results,
            identical=equal,
        )
    )
    corpus.write_once(args.out, data, args.verify)
    print(digest(data))
    if not equal:
        raise SystemExit("changed observations")


if __name__ == "__main__":
    main()
