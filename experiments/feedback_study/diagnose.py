"""Post hoc contact comparison and longitudinal error audit on combined drives."""

from __future__ import annotations

from pathlib import Path
import argparse
from collections import defaultdict

import numpy as np

from rover_dynamics.episodes import BLOCK
from rover_replay.records import canonical, digest, seal
from trajectory_study.route import MOVING, INTERVALS
from . import archive as A

CUT = MOVING * BLOCK
FEEDBACK = CUT - INTERVALS * BLOCK


def distance_replay(observations, hold, force, p, target, u):
    """Positive residual denotes a position past the original goal on world x."""
    if hold is not None or np.max(force) > 1.0:
        return None
    return dict(
        final_x_m=float(p[-1, 0] - target[0]),
        final_abs_y_m=float(abs(p[-1, 1] - target[1])),
        final_abs_yaw_rad=float(abs(p[-1, 2] - target[2])),
        at_coast_x_m=float(p[CUT, 0] - target[0]),
        coast_x_m=float(p[-1, 0] - p[CUT, 0]),
        belief_x_m=float(observations[-1, 0] - p[FEEDBACK, 0]),
        final_demand_mps=float(np.mean(u[FEEDBACK:CUT])),
    )


def collect(repo):
    if (
        repo.recipe["seed"] != A.SEED
        or repo.recipe["part"] != "combined"
        or repo.recipe["groups"] != A.SIZES["combined"]
    ):
        raise ValueError("wrong tracking panel")
    values = defaultdict(list)
    hits = {}
    for row, x in repo.read():
        strike = {}
        for j, k in enumerate(repo.recipe["arms"]):
            summary = row["arms"][k]["summary"]
            peak = x["peak"][j]
            if np.max(peak) > 1.0:
                strike[k] = dict(
                    ms=summary["impact"]["first_ms"],
                    at=summary["impact"]["geometry"],
                    peak_n=float(np.max(peak)),
                    sampled=bool((peak[:, -1] > 1.0).any()),
                )
            m = distance_replay(
                x["feedback"][j],
                summary["first_hold"],
                peak,
                x["poses"][j],
                x["intended"][j, -1],
                x["commands"][j],
            )
            if m is not None:
                values[k].append(m)
        if strike:
            hits[str(row["index"])] = strike

    def stats(records):
        return dict(
            n=len(records),
            medians={k: float(np.median([r[k] for r in records])) for k in records[0]},
            beyond_80mm=sum(r["final_x_m"] > 0.08 for r in records),
            short_80mm=sum(r["final_x_m"] < -0.08 for r in records),
        )

    return dict(
        source=repo.inventory()[1],
        clear={k: stats(rows) for k, rows in values.items()},
        impacts=hits,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    result = {k: collect(A.source(a.archive, k, "combined")) for k in A.F.FAMILIES}
    raw = (
        canonical(
            dict(
                format="tracking-overrun-1",
                scope="synthetic-post-hoc",
                code=digest(Path(__file__).read_bytes()),
                results=result,
            )
        )
        + b"\n"
    )
    if a.verify:
        if a.report.read_bytes() != raw:
            raise ValueError("overrun audit changed")
    else:
        seal(a.report, raw)
    print(digest(raw))


if __name__ == "__main__":
    main()
