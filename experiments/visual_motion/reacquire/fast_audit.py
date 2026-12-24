"""Reconstruct both implementations and check every output against the fixed contract."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, seal
from study_io import opencv
from . import (
    accelerated as fast,
    bundle,
    cache,
    data,
    features,
    observer,
    wide,
    compete,
)

FIELDS = (
    "projection",
    "local_supported",
    "local_credible",
    "projected_supported",
    "projected_credible",
    "wide_reason",
    "retained_reason",
)
ESTIMATES = ("spectral", "projected", "selected", "checked", "retained")


def inputs():
    import _ground_alignment as native

    paths = Path(__file__).resolve().parents[3] / "tools" / "ground_alignment"
    return dict(
        reference=cache.identity(),
        native=digest(Path(native.__file__).read_bytes()),
        project={
            k: digest((paths / k).read_bytes())
            for k in ("CMakeLists.txt", "tiles.hpp", "registration.hpp", "binding.cpp")
        },
        modules={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (data, wide, compete, fast.fast_plane, fast, observer, bundle)
        },
        audit=digest(Path(__file__).read_bytes()),
    )


def reference(e, reader):
    m = features.measure(e)
    a = {k: v[None] for k, v in m.arrays().items()}
    candidates = features.variants(a, reader)
    selected = candidates[reader.method][0]
    weight = (
        float(reader.fraction("appearance", m.spectral[1:2])[0])
        if m.supported[1]
        else 0.0
    )
    large = wide.confirm(e, wide.proposal(e))
    retained = compete.decide(e, large)
    return fast.Result(
        m.status,
        bool(m.supported[0]),
        bool(m.accepted[0]),
        bool(m.supported[1]),
        bool(m.accepted[1]),
        large.reason,
        retained.reason,
        weight,
        candidates["spectral"][0],
        candidates["projected"][0],
        selected,
        selected if large.delta is None else large.delta,
        selected if retained.delta is None else retained.delta,
    )


def difference(e, truth, baseline, candidate):
    statuses = [k for k in FIELDS if getattr(baseline, k) != getattr(candidate, k)]
    shifts = {}
    crossings = []
    for name in ESTIMATES:
        a = getattr(baseline, name)
        b = getattr(candidate, name)
        if any(t.shape != (2,) or not np.isfinite(t).all() for t in (a, b)):
            raise ValueError("nonfinite camera correction")
        shifts[name] = float(np.linalg.norm(a - b))
        if (np.linalg.norm(e.prior + a - truth) > 0.08) != (
            np.linalg.norm(e.prior + b - truth) > 0.08
        ):
            crossings.append(name)
    return dict(
        statuses=statuses,
        crossings=crossings,
        difference=shifts,
        weight=abs(candidate.weight - baseline.weight),
    )


def summarize(rows):
    worst = {k: max(x["difference"][k] for x in rows) for k in ESTIMATES}
    return dict(
        n=len(rows),
        largest_m=worst,
        largest_weight=max(x["weight"] for x in rows),
        differences=[
            dict(
                index=r["index"],
                statuses=r["statuses"],
                crossings=r["crossings"],
                difference=r["difference"],
            )
            for r in rows
            if r["statuses"] or r["crossings"] or max(r["difference"].values()) > 0.0001
        ],
        changed_values=sum(any(r["difference"].values()) for r in rows),
        projections=dict(Counter(r["projection"] for r in rows)),
        cases=digest(canonical(rows)),
    )


def compare(x, reader):
    e = cache.observations(x)
    first = fast.prepare(e.pixels[0], e.rotations[0])
    original = reference(e, reader)
    optimized = fast.estimate(e, reader)
    cached = fast.estimate(e, reader, first)
    if any(
        getattr(optimized, k) != getattr(cached, k) for k in (*FIELDS, "weight")
    ) or any(
        not np.array_equal(getattr(optimized, k), getattr(cached, k)) for k in ESTIMATES
    ):
        raise ValueError("first-frame cache altered the returned estimate")
    changes = difference(e, x["truth"], original, optimized)
    return dict(
        **changes,
        projection=original.projection,
        original={k: getattr(original, k).tolist() for k in ESTIMATES},
        optimized={k: getattr(optimized, k).tolist() for k in ESTIMATES},
    )


def run(directory, out, *, pilot=False, verify=False, progress=None):
    opencv.serial()
    reader = bundle.load()
    parts = {}
    for name in ("dev", *tuple(data.SIZES)[2:]):
        source = data.repository(directory, name, pilot)
        records = []
        for row, x in source.read(
            index=(0 if pilot else 218) if name == "dev" else None
        ):
            records.append(dict(index=row["index"], **compare(x, reader)))
            if progress and len(records) % 128 == 0:
                progress(f"{name} {len(records)}")
        parts[name] = dict(source=source.inventory()[1], **summarize(records))
        if progress:
            progress(
                str(
                    (
                        name,
                        len(parts[name]["differences"]),
                        max(parts[name]["largest_m"].values()),
                    )
                )
            )
    report = dict(
        format="return-comparison-1",
        pilot=pilot,
        scope="synthetic",
        selection=reader.key,
        code=inputs(),
        parallel=opencv.verify(),
        parts=parts,
        equivalent=not any(p["differences"] for p in parts.values()),
    )
    raw = canonical(report) + b"\n"
    if verify:
        if out.read_bytes() != raw:
            raise ValueError("different accelerated decisions")
    else:
        seal(out, raw)
    return digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("directory", "out"):
        p.add_argument(k, type=Path)
    for k in ("pilot", "verify"):
        p.add_argument("--" + k, action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda line: print(line, flush=True)))


if __name__ == "__main__":
    main()
