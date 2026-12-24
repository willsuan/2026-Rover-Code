"""Paired, whole-maneuver comparisons on saved paths from the DRIVE tables."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from rover_replay.records import canonical, digest, parse
from . import forecast as F, metrics as M, data as D, base as B

DRAWS = 4000
BLOCK = 8
SEED = 741931


def read(root, doc):
    p = Path(root) / doc["vehicle"] / doc["split"]
    file = p.with_suffix(".bin")
    if file.stat().st_size != 8 * int(np.prod(doc["shape"])):
        raise ValueError("path dimensions changed")
    payload = file.read_bytes()
    raw = p.with_suffix(".json").read_bytes()
    expected = dict(**doc, sha256=digest(payload))
    if parse(raw) != expected or raw != canonical(expected) + b"\n":
        raise ValueError("forecast identity changed")
    z = np.frombuffer(payload, dtype="<f8").reshape(doc["shape"])
    D.check_array(z, tuple(doc["shape"]))
    return dict(zip(doc["methods"], z, strict=True)), digest(raw)


def weights(n, rng):
    """Counts of each interval in each resample. All methods use the same counts."""
    if n < BLOCK:
        raise ValueError("recording too short")
    starts = rng.integers(0, n, size=(DRAWS, (n + BLOCK - 1) // BLOCK))
    ids = (starts[:, :, None] + np.arange(BLOCK)).reshape(DRAWS, -1)[:, :n] % n
    flat = ids + np.arange(DRAWS)[:, None] * n
    return np.bincount(flat.ravel(), minlength=DRAWS * n).reshape(DRAWS, n) / n


def comparisons(split):
    pairs = []
    for n in D.SHOTS if split == "shift" else (0,):
        suffix = f"+{n}" if n else ""
        for other in ("ideal", "identified", "kernel", "direct", "blind"):
            pairs.append(("residual" + suffix, other + suffix))
        for a, b in (
            ("kernel", "identified"),
            ("direct", "identified"),
            ("identified", "ideal"),
        ):
            pairs.append((a + suffix, b + suffix))
        if n:
            pairs.extend((k + suffix, k) for k in F.METHODS)
    return pairs


def paired(grouped, split):
    """One row per *interval* and one column per method. Weight vehicles equally."""
    if set(grouped) != set(D.ROBOTS):
        raise ValueError("all platforms required")
    labels = F.names(split)
    rng = np.random.default_rng(SEED)
    boot = []
    observed = []
    for vehicle in D.ROBOTS:
        a = grouped[vehicle]
        if a.ndim != 2 or a.shape[1] != len(labels) or not np.isfinite(a).all():
            raise ValueError("incomplete method matrix")
        observed.append(a.mean(axis=0))
        boot.append(weights(len(a), rng) @ a)
    observed = np.stack(observed)
    avg = observed.mean(axis=0)
    boot = np.stack(boot).mean(axis=0)
    contrasts = {}
    for a, b in comparisons(split):
        i, j = labels.index(a), labels.index(b)
        diff = boot[:, i] - boot[:, j]
        contrasts[a + " vs " + b] = dict(
            delta=float(avg[i] - avg[j]),
            interval=np.percentile(diff, [2.5, 97.5]).tolist(),
            per_vehicle={
                k: float(v[i] - v[j]) for k, v in zip(D.ROBOTS, observed, strict=True)
            },
        )
    return dict(
        seed=SEED,
        block=BLOCK,
        draws=DRAWS,
        intervals={k: len(v) for k, v in grouped.items()},
        normalized=dict(zip(labels, avg.tolist(), strict=True)),
        contrasts=contrasts,
    )


def score(data, paths, hashes, split):
    detail = {}
    grouped = {}
    for vehicle in D.ROBOTS:
        doc = F.metadata(vehicle, split, hashes[vehicle])
        pred, key = read(paths, doc)
        p = D.load(data, vehicle, split)
        if p.groups.tolist() != doc["groups"]:
            raise ValueError("row order changed")
        rows = {k: M.samples(p.request.robot, p.target, v) for k, v in pred.items()}
        detail[vehicle] = dict(
            table=p.source,
            predictions=key,
            early_ids=p.early,
            n=len(p.target),
            intervals=len(p.groups),
            methods={k: M.summarize(v) for k, v in rows.items()},
        )
        grouped[vehicle] = np.stack(
            [rows[k][:, -1].reshape(-1, D.ROWS).mean(1) for k in F.names(split)], axis=1
        )
    return dict(platforms=detail, comparison=paired(grouped, split))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "base", "readers", "paths", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    hashes = {
        v: F.load(args.base, args.readers, v, pilot=args.pilot)[-1] for v in D.ROBOTS
    }
    groups = {
        k: score(args.data, args.paths, hashes, k)
        for k in (("dev",) if args.pilot else ("same", "shift"))
    }
    result = dict(
        format="field-response-evaluation-1",
        pilot=args.pilot,
        groups=groups,
        recipe=digest(Path(__file__).read_bytes()),
    )
    print(B.save(args.out, result, args.verify), flush=True)
    for split, report in groups.items():
        c = report["comparison"]
        print(
            split, c["intervals"], c["contrasts"]["residual vs identified"], flush=True
        )


if __name__ == "__main__":
    main()
