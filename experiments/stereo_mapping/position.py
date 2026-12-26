"""Secondary survey of already sealed image-only increments in the CPU replay."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_odometry import audit
from stereo_odometry.window.source import resolve


def increments(primary, checked):
    """Translate only matched observations into the existing odometry scorer."""
    if checked["section"] != primary["section"] or checked["model"] != primary["model"]:
        raise ValueError("different pose evidence")
    index = {row["index"]: row for row in checked["frames"]}
    accepted = [r["index"] for r in primary["rows"] if r["status"] == "ok"]
    if list(index) != accepted or len(checked["frames"]) != len(accepted):
        raise ValueError("different pose order")
    records = []
    for row in primary["rows"][1:]:
        if row["status"] == "ok":
            t = index[row["index"]]["previous_from_current"]
            reading = dict(accepted=True, transform=t)
        elif row["status"] in ("lost", "gap"):
            reading = dict(accepted=False, reason=row.get("reason", row["status"]))
        else:
            raise ValueError("unknown interval")
        records.append(
            dict(matching_ns=0, methods=dict(camera=dict(solve_ns=0, **reading)))
        )
    return records


def position(root, measurements, roundoff):
    source = measurements.read_bytes()
    replay = roundoff.read_bytes()
    primary, checked = parse(source), parse(replay)
    if checked["primary"] != digest(source):
        raise ValueError("changed mapping results")
    route = resolve(primary["section"])
    if (
        primary["archive"] != route.archive
        or [row["index"] for row in primary["rows"]]
        != list(range(route.first, route.last + 1))
        or primary["rows"][0]["status"] != "start"
    ):
        raise ValueError("incomplete mapping route")
    records = increments(primary, checked)
    # Only this pass reads the starting alignment and independent GPS positions.
    initial, gps = route.reference(root)
    metrics = audit.score(records, initial, gps, "camera")
    metrics.pop("compute_ms")
    metrics.pop("estimated_enu_prefix")
    return dict(
        section=route.number,
        replay=digest(replay),
        distance_m=float(np.linalg.norm(np.diff(gps, axis=0), axis=1).sum()),
        metrics=metrics,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("measurements", type=Path)
    p.add_argument("roundoff", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = position(a.root, a.measurements, a.roundoff)
    seal(a.output, canonical(result))
    print(result)


if __name__ == "__main__":
    main()
