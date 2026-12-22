"""Independent position audit with start orientation only, no scale fit."""

from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform

import cv2 as cv
import numpy as np

from . import devon
from .pipeline import estimate
from .sparse import match


def orientation(source, number):
    first, last = devon.SEQUENCES[number]
    r = np.loadtxt(devon.log(source, "known-orientations"))
    (row,) = r[r[:, 0] == first]
    axis = row[1:4]
    if abs(np.linalg.norm(axis) - 1.0) > 1e-5:
        raise ValueError("invalid_initial_rotation")
    # Dataset axis-angle convention uses a *negative* skew term.
    camera_to_enu = cv.Rodrigues(-axis * row[4] / np.linalg.norm(axis))[0]
    return camera_to_enu


def reference(source, number):
    first, last = devon.SEQUENCES[number]
    camera_to_enu = orientation(source, number)
    gps = np.loadtxt(devon.log(source, "gps-topocentric"))[first - 1 : last]
    if (
        not np.array_equal(gps[:, 0], np.arange(first, last + 1))
        or not np.isfinite(gps).all()
    ):
        raise ValueError("survey_index")
    return camera_to_enu, gps[:, 1:] - gps[0, 1:]


def stats(x):
    if not len(x):
        return None
    return dict(
        n=len(x),
        median=float(np.median(x)),
        p95=float(np.percentile(x, 95)),
        max=float(np.max(x)),
        rms=float(np.sqrt(np.mean(np.square(x)))),
    )


def score(rows, camera_to_enu, gps, key):
    if len(gps) != len(rows) + 1:
        raise ValueError("path_length")
    reference_step = np.linalg.norm(np.diff(gps, axis=0), axis=1)
    travelled = np.r_[0.0, np.cumsum(reference_step)]
    path = [np.eye(4)]
    segment = [0]
    lengths = []
    times = []
    rejects = Counter()
    for i, row in enumerate(rows):
        data = row["methods"][key]
        times.append((row["matching_ns"] + data["solve_ns"]) * 1.0e-6)
        if not data["accepted"]:
            rejects[data["reason"]] += 1
            path.append(np.eye(4))
            segment.append(segment[-1] + 1)
            continue
        t = np.asarray(data["transform"])
        if (
            t.shape != (4, 4)
            or not np.isfinite(t).all()
            or not np.array_equal(t[3], [0.0, 0.0, 0.0, 1.0])
            or np.linalg.det(t[:3, :3]) < 0.99999
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
        ):
            raise ValueError("odometry_transform")
        lengths.append(abs(float(np.linalg.norm(t[:3, 3])) - reference_step[i]))
        path.append(path[-1] @ t)
        segment.append(segment[-1])
    xyz = np.array(path)[:, :3, 3]
    delta = np.asarray(segment)
    prefix = int(np.count_nonzero(delta == 0))
    pos = xyz[:prefix] @ camera_to_enu.T
    residual = pos - gps[:prefix]
    distance = np.linalg.norm(residual, axis=1)
    horizontal = np.linalg.norm(residual[:, :2], axis=1)
    spans = {}
    # Endpoint chord lengths are comparable without a surveyed orientation
    # at every frame. Windows crossing a gap cannot count as assessed.
    for n in (1, 5, 10, 25):
        j = np.searchsorted(travelled, travelled + n)
        i = np.flatnonzero(j < len(xyz))
        windows = len(i)
        i = i[delta[i] == delta[j[i]]]
        true = np.linalg.norm(gps[j[i]] - gps[i], axis=1)
        estimate = np.linalg.norm(xyz[j[i]] - xyz[i], axis=1)
        spans[str(n)] = dict(
            possible=windows,
            measured=len(i),
            chord_error_m=stats(np.abs(true - estimate)),
        )
    return dict(
        accepted=len(lengths),
        rejected=dict(rejects),
        intervals=len(rows),
        continuous=prefix == len(gps),
        prefix_pairs=prefix,
        prefix_m=float(travelled[prefix - 1]),
        prefix_end_error_m=float(distance[-1]),
        end_error_m=float(distance[-1]) if prefix == len(gps) else None,
        end_horizontal_m=float(horizontal[-1]) if prefix == len(gps) else None,
        prefix_position_m=stats(distance),
        prefix_horizontal_m=stats(horizontal),
        absolute_step_length_error_m=stats(lengths),
        windows=spans,
        compute_ms=stats(times),
        estimated_enu_prefix=pos.tolist(),
    )


def summarize(result):
    return {
        k: {
            a: v
            for a, v in data.items()
            if a not in ("estimated_enu_prefix", "windows")
        }
        for k, data in result["scores"].items()
    }


def digest(rows):
    fields = [
        dict(
            first=r["first"],
            second=r["second"],
            delta_us=r["delta_us"],
            tracks=r["tracks"],
            methods={
                name: {k: v for k, v in m.items() if k != "solve_ns"}
                for name, m in r["methods"].items()
            },
        )
        for r in rows
    ]
    return hashlib.sha256(
        json.dumps(
            fields, allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def run(source, number, *, methods, budget, matcher=match):
    # The complete estimator pass precedes any use of the position reference.
    rows = estimate(
        devon.frames(source, number), methods=methods, budget=budget, matcher=matcher
    )
    fingerprint = digest(rows)
    initial, gps = reference(source, number)
    start, end = devon.SEQUENCES[number]
    if len(rows) != end - start or any(
        r["first"] != start + i or r["second"] != start + i + 1
        for i, r in enumerate(rows)
    ):
        raise ValueError("sequence_length")
    scores = {key: score(rows, initial, gps, key) for key in methods}
    files = ["rover-traverse-logs.zip", devon.name(number)]
    return dict(
        scope="devon-island-stereo-increments",
        sequence=number,
        initial_frame=start,
        final_frame=end,
        distance_m=float(np.linalg.norm(np.diff(gps, axis=0), axis=1).sum()),
        gps_relative_enu=gps.tolist(),
        initial_rotation=initial.tolist(),
        source=devon.SITE,
        files={k: devon.HASHES[k] for k in files},
        budget=budget,
        matcher=matcher.__module__
        + "."
        + getattr(matcher, "__name__", type(matcher).__name__),
        counts=getattr(matcher, "counts", None),
        opencv=cv.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        decision_digest=fingerprint,
        scores=scores,
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("sequence", type=int, choices=devon.SEQUENCES)
    p.add_argument("output", type=Path)
    p.add_argument("--budget", type=int, default=600)
    p.add_argument("--bias-test", action="store_true")
    p.add_argument("--tracking", choices=["flow", "features", "hybrid"], default="flow")
    a = p.parse_args()
    engine = match
    if a.tracking != "flow":
        from .descriptors import Recovery

        engine = Recovery(selective=a.tracking == "hybrid")
    arms = ["pnp", "stereo"] + (["bias_test"] if a.bias_test else [])
    data = run(a.source, a.sequence, methods=arms, budget=a.budget, matcher=engine)
    with a.output.open("x") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print(json.dumps(summarize(data), allow_nan=False))
