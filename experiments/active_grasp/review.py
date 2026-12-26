"""Review a saved stationary RGB-D pair. No motion target is exported."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from grasp_revisit import recording
from grip_depth import pair_review
from rover_replay.records import canonical, digest, parse
from . import bundles, policy


def inspect(folder, bundle):
    path = folder / "capture.json"
    if path.stat().st_size > 100000:
        raise ValueError("capture metadata size")
    raw = path.read_bytes()
    spec = parse(raw)
    rgb, z = pair_review.read_arrays(
        folder / "frames.npz", spec["sha256"], extended=True
    )
    result = policy.inspect(
        spec, rgb, z, bundle.readers, bundle.model, bundle.limits, only="guarded"
    )
    return dict(
        format="stationary-grip-review-v1",
        scope="offline-diagnostic",
        approval=False,
        source=spec["source"],
        run=spec["run_id"],
        input=digest(raw),
        readers=bundles.KEY,
        first_ms=spec["first_ms"],
        last_ms=spec["now_ms"],
        stage=result.stage,
        prior=result.adaptive_reason,
        agreement=[asdict(a) for a in result.agreement.get("learned", ())],
        limit=bundle.limits["learned"],
        counts=result.counts,
        decisions={k: recording.describe(v) for k, v in result.decisions.items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    doc = inspect(a.capture, bundles.load())
    key = recording.save(a.output, canonical(doc) + b"\n", a.verify)
    print(key, {k: v["outcome"] for k, v in doc["decisions"].items()})


if __name__ == "__main__":
    main()
