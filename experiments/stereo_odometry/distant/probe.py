"""Check development-only visual support for an independent bearing measurement."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from rover_replay.records import digest
from stereo_odometry.centres import recording
from stereo_odometry.exposure_transfer import capture
from stereo_odometry.trails import record, timing

from . import support

LIMIT = 64


def segments(rows, spacing):
    if not np.isfinite(spacing) or not 0.2 <= spacing <= 5:
        raise ValueError("unsupported displacement")
    start = 0
    pose = np.eye(4)
    anchors = []
    for i, row in enumerate(rows[1:], 1):
        if row["accepted"]:
            pose = pose @ np.asarray(row["transform"])
            if np.trace(pose[:3, :3]) > 1 + 2 * np.cos(0.25) and i - start <= 40:
                if np.linalg.norm(pose[:3, 3]) < spacing:
                    continue
                anchors.append((start, i, pose))
        start = i
        pose = np.eye(4)
    count = len(anchors)
    if count > LIMIT:
        ids = np.rint(np.linspace(0, count - 1, LIMIT)).astype(int)
        anchors = [anchors[i] for i in ids]
    return count, anchors


def run_section(root, prior, number, spacing):
    if number not in recording.DEVELOPMENT:
        raise ValueError("development only")
    data, key = recording.reference(root, prior, number, "original")
    total, anchors = segments(data["observations"], spacing)
    if not anchors:
        raise ValueError("no candidate anchor pairs")
    wanted = {i for a, b, _ in anchors for i in (a, b)}
    route = record.route(number)
    frames = {
        i: pair for i, (_, _, pair) in enumerate(route.frames(root)) if i in wanted
    }
    info = []
    for a, b, pose in anchors:
        _, row = support.observe(frames[a], frames[b], pose)
        info.append(row)
    stats = {
        k: np.percentile([r[k] for r in info], [10, 50, 90]).round(4).tolist()
        for k in info[0]
    }
    useful = sum(
        r["tracked"] >= 10
        and r["spread"] >= 3
        and r["width"] >= 160
        and r["height"] >= 18
        for r in info
    )
    broad = sum(
        r["tracked"] >= 6 and r["spread"] >= 3 and r["width"] >= 100 for r in info
    )
    dense = sum(
        r["tracked"] >= 20
        and r["spread"] >= 4
        and r["width"] >= 200
        and r["height"] >= 20
        for r in info
    )
    return dict(
        source=key["exposures"],
        pairs=len(info),
        possible=total,
        quantiles=stats,
        broad=broad,
        useful=useful,
        dense=dense,
    )


def run(root, prior, out, spacing=1.5, *, verify=False):
    timing.preflight()
    report = {}
    for n in recording.DEVELOPMENT:
        result = run_section(root, prior, n, spacing)
        print(n, result, flush=True)
        report[str(n)] = result
    return capture.write(
        out,
        dict(
            format="long-bearing-support-1",
            spacing_m=spacing,
            sections=report,
            driver=digest(Path(__file__).read_bytes()),
            source=digest(Path(support.__file__).read_bytes()),
        ),
        verify,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--spacing", type=float, default=1.5)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
