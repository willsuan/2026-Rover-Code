"""Describe the conditional cost of predictions that actually took the fallback."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from hazard_map.evaluate import PARTS
from rover_replay.records import canonical, digest, natural, parse, seal

from . import recheck, runtime, timing


def cases(source, record):
    """Use the entire fresh-set activation list from an already verified run."""
    for part in PARTS:
        meta = record["parts"][part]
        key, images = timing.examples(source, part, meta["n"], recheck.FRESH)
        if key != meta["source"]:
            raise ValueError("different fallback images")
        for arm, indices in meta["rechecked"].items():
            if sorted(set(indices)) != indices:
                raise ValueError("duplicate fallback indices")
            for i in indices:
                yield [part, arm, natural(i, 0, len(images) - 1)], images[i]


def summary(rows):
    out = {}
    for arm in sorted({x["case"][1] for x in rows}):
        values = (
            np.array([natural(x["ns"], 1) for x in rows if x["case"][1] == arm]) / 1e6
        )
        out[arm] = dict(
            n=len(values),
            median_ms=float(np.median(values)),
            p95_ms=float(np.quantile(values, 0.95)),
            maximum_ms=float(values.max()),
        )
    return out


def run(source, folder, compiled, review, out, *, verify=False):
    methods = runtime.Methods(folder, compiled)
    raw = review.read_bytes()
    doc = parse(raw)
    if (
        doc["passed"] is not True
        or doc["selection"] != methods.key
        or doc["graphs"] != methods.graph_id
        or doc["seed"] != recheck.FRESH
        or doc["band"] != recheck.BAND
        or doc["code"]["review"] != digest(Path(recheck.__file__).read_bytes())
    ):
        raise ValueError("incompatible numerical review")
    # Compare every rechecked prediction with the reference again. An audit
    # retains the original measured times while recomputing outputs and order.
    rows = []
    samples = list(cases(source, doc))
    saved = parse(out.read_bytes())["rows"] if verify else [None] * len(samples)
    for (case, image), previous in zip(samples, saved, strict=True):
        arm = case[1]
        ref = recheck.predict(methods, arm, image, reference=True)
        start = perf_counter_ns()
        decision = recheck.predict(methods, arm, image)
        elapsed = perf_counter_ns() - start
        if (
            not decision.rechecked
            or decision.reason != ref.reason
            or not np.array_equal(decision.measured, ref.measured)
            or not np.array_equal(decision.raised, ref.raised)
        ):
            raise ValueError("fallback changed")
        rows.append(
            dict(
                case=case,
                ns=previous["ns"] if verify else elapsed,
                output=recheck.fingerprint(decision),
            )
        )
    result = dict(
        format="survey-triggered-1",
        scope="synthetic",
        review=digest(raw),
        code=digest(Path(__file__).read_bytes()),
        rows=rows,
        summary=summary(rows),
    )
    data = canonical(result) + b"\n"
    if verify:
        if out.read_bytes() != data:
            raise ValueError("changed fallback sample")
    else:
        seal(out, data)
    return result["summary"], digest(data)


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "folder", "compiled", "review", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
