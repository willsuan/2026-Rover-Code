"""Time geometric queries on all missed marks. Exclude reading and camera simulation."""

from __future__ import annotations

import argparse
from math import isclose
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from rover_replay.records import digest, parse, canonical
from optical_release import reader
from .limit import GEOMETRY, GAP, rays
from .scenes import SCOPE
from .shadow import Sight


def bench(source, repeats):
    raw = source.read_bytes()
    if digest(raw) != GEOMETRY or type(repeats) is not int or not 1 <= repeats <= 20:
        raise ValueError("expected the original optical geometry and 1 to 20 repeats")
    rows = parse(raw)["items"]
    timings = {k: [] for k in ("build", "fixed", "rays", "at_50", "at_200")}

    def timed(key, fn, *args, **kwargs):
        start = perf_counter_ns()
        value = fn(*args, **kwargs)
        timings[key].append(perf_counter_ns() - start)
        return value

    for row in rows:
        for test in row["tests"]:
            inp = (row["boxes"], test["camera"], test["corners"], test["code"])
            ref = Sight.build(*inp).fixed()
            for i in range(repeats):
                m = timed("build", Sight.build, *inp)

                def fixed():
                    return timed("fixed", m.fixed)

                def query():
                    k, d = timed("rays", rays, *inp, (0, 0))
                    return k / d

                a, b = (fixed(), query()) if i % 2 == 0 else (query(), fixed())
                if not all(isclose(ref, v, abs_tol=0.001) for v in (a, b)):
                    raise ArithmeticError("different geometry")

                def disk(radius):
                    return timed("at_" + str(radius), m.optimize, radius, gap=GAP)

                for result in (
                    (disk(50), disk(200)) if i % 2 == 0 else (disk(200), disk(50))
                ):
                    if result["value"] > ref + 1e-8:
                        raise ArithmeticError("lost zero shift")
    summary = {
        k: dict(
            n=len(x),
            median=float(np.median(x)) * 1e-6,
            p95=float(np.quantile(x, 0.95)) * 1e-6,
            total=float(sum(x)) * 1e-6,
        )
        for k, x in timings.items()
    }
    return dict(
        **SCOPE,
        format="table-query-time-1",
        unit="ms",
        repeats=repeats,
        geometry=GEOMETRY,
        timings=summary,
        aggregate_speed_ratio=summary["rays"]["total"] / summary["fixed"]["total"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    result = bench(Path(__file__).with_name("data") / "geometry.json", a.repeats)
    print(result)
    print(reader.save(a.output, canonical(result) + b"\n", False))


if __name__ == "__main__":
    main()
