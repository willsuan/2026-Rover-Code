"""Replay the matched Utah crop pairs from the elevation study."""

from pathlib import Path
import statistics

import numpy as np

from .planning import Terrain
from .records import digest, parse

AXES = (44, 128, 212)
CASES = [((20.0, float(a)), (236.0, float(b))) for a in AXES for b in AXES] + [
    ((float(a), 236.0), (float(a), 20.0)) for a in AXES
]


def terrain_trial(source: Path) -> dict:
    meta = parse((source / "source.json").read_bytes())
    rows = []
    for key in ("west", "central", "east"):
        z = np.load(source / ("utah_" + key) / "elevation.npy", allow_pickle=False)
        sha = digest(z.astype("<f4").tobytes())
        if (
            z.shape != (257, 257)
            or meta["spacing_m"] != 1
            or sha != meta["patches"][key]["source_float32_le_sha256"]
        ):
            raise ValueError("unexpected patch or resolution")
        grid = Terrain(z[::-1], np.zeros_like(z, bool), 1.0, (0.0, 0.0), 0.81)
        for start, goal in CASES:
            row = {"patch": key, "sha256": sha, "start": start, "goal": goal}
            for name, weight in [("distance", 0.0), ("slope", 1.0)]:
                try:
                    path = grid.solve(start, goal, slope_weight=weight)
                except ValueError as exc:
                    row[name] = {"found": False, "reason": str(exc)}
                else:
                    if not all(
                        grid.free_segment(a, b)
                        for a, b in zip(path.points, path.points[1:])
                    ):
                        raise ValueError("blocked output edge")
                    row[name] = {
                        "found": True,
                        "length_m": path.length_m,
                        "above_10_m": path.above_10_deg_m,
                        "expanded": path.expanded,
                        "points": path.points,
                    }
            rows.append(row)
    pairs = [r for r in rows if r["distance"]["found"] and r["slope"]["found"]]
    metrics = {}
    for key in ("distance", "slope"):
        metrics[key] = dict(
            length_m=sum(r[key]["length_m"] for r in pairs),
            above_10_m=sum(r[key]["above_10_m"] for r in pairs),
            median_expanded=statistics.median(r[key]["expanded"] for r in pairs)
            if pairs
            else None,
        )
    return dict(
        scope="regional_terrain",
        attempted=len(rows),
        paired=len(pairs),
        metrics=metrics,
        routes=rows,
    )
