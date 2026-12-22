"""Secondary, retrospective analysis for the first long pause of sequence 21.

The original run and all gaps remain in the parent audit. Register a new
orientation after the first break, with zero initial translation in a new
segment. Never treat that registration as motion across the missing interval.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np

from . import devon
from .motion import solve
from .descriptors import Recovery
from .audit import orientation, reference, digest, score
from .aiding import observations, apply


def register(source):
    stream = devon.frames(source, 21)
    _, _, a = next(stream)
    _, _, b = next(stream)
    stream.close()
    pair = Recovery()(a, b)
    anchor = solve(devon.CAMERA, pair, "stereo")
    if (
        anchor.inliers < 40
        or anchor.inliers < 0.6 * len(pair)
        or anchor.cells < 6
        or anchor.p95_px > 0.75
    ):
        raise ValueError("insufficient_orientation_support")
    rotation = anchor.previous_from_current[:3, :3]
    return orientation(source, 21) @ rotation, dict(
        candidates=len(pair),
        inliers=anchor.inliers,
        p95_px=anchor.p95_px,
        cells=anchor.cells,
        relative_rotation=rotation.tolist(),
    )


def section(source, before, method="stereo"):
    rows = before["rows"]
    if (
        before["sequence"] != 21
        or digest(rows) != before["decision_digest"]
        or before["scope"] != "devon-island-stereo-increments"
    ):
        raise ValueError("expected_sequence_21")
    times = devon.times(source, 21)
    if len(rows) != len(times) - 1 or any(
        row["first"] != 48124 + i
        or row["second"] != 48125 + i
        or row["delta_us"] != times[i + 1] - times[i]
        for i, row in enumerate(rows)
    ):
        raise ValueError("mismatched_sequence")
    gaps = [i for i, r in enumerate(rows) if r["delta_us"] > 3_000_000]
    if gaps != [0, 851, 852] or any(
        rows[i]["methods"][method].get("reason") != "capture_gap" for i in gaps
    ):
        raise ValueError("expected_boundary_gaps")
    start, stop = 1, 851
    kept = rows[start:stop]
    stamps = times[start : stop + 1]
    initial, anchor = register(source)
    events = observations(source, stamps)
    records = [
        dict(
            first=r["first"],
            second=r["second"],
            delta_us=r["delta_us"],
            tracks=r["tracks"],
            matching_ns=r["matching_ns"],
            methods={"vision": r["methods"][method]},
        )
        for r in kept
    ]
    logs = {}
    for key, gain in (("tilt", 0.0), ("tilt_sun", 0.075)):
        seq, logs[key] = apply(kept, method, initial, stamps, events, gain)
        for r, m in zip(records, seq, strict=True):
            r["methods"][key] = m
    checksum = digest(records)
    _, gps = reference(source, 21)
    relative = gps[start : stop + 1] - gps[start]
    scores = {
        m: score(records, initial, relative, m) for m in ("vision", "tilt", "tilt_sun")
    }
    return dict(
        scope="devon-secondary-contiguous-section",
        sequence=21,
        method=method,
        excluded=[
            dict(
                first=rows[i]["first"],
                second=rows[i]["second"],
                gap_us=rows[i]["delta_us"],
            )
            for i in gaps
        ],
        start_frame=kept[0]["first"],
        end_frame=kept[-1]["second"],
        initial_rotation=initial.tolist(),
        orientation_only=anchor,
        source=devon.SITE,
        inputs=before["decision_digest"],
        decision_digest=checksum,
        logs=logs,
        rows=records,
        scores=scores,
        gps_relative_enu=relative.tolist(),
        distance_m=float(np.linalg.norm(np.diff(relative, axis=0), axis=1).sum()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("audit", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--method", choices=("pnp", "stereo"), default="stereo")
    a = p.parse_args()
    result = section(a.source, json.loads(a.audit.read_bytes()), a.method)
    with a.output.open("x") as f:
        json.dump(result, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    print(
        result["distance_m"], {k: r["end_error_m"] for k, r in result["scores"].items()}
    )
