"""Export measured tool geometry, observed exclusion sets and actual branches."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from active_grasp import demo, sensors
from grasp_revisit import recording
from grip_depth.contact import DESTINATION
from grip_recourse.demo import capture
from rover_replay.records import canonical

from . import reader as R, trial as T


def select(folder, b, pilot):
    kinds = (
        "guarded_gain",
        "turn_failure",
        "regression",
        "fine_gain",
        "limited_gain",
        "guard_refusal",
        "still_missed",
        "contact",
        "held",
        "unchanged",
    )
    found = {k: [] for k in kinds}
    for part in ("matched", "appearance"):
        rows, _ = T.load(folder, part, b, pilot)
        for row in rows:

            def add(kind, value=0):
                found[kind].append((value, part, row))

            if not row["evidence"]["grip"]["proposed"]:
                add("held")
                continue
            before = T.selected(row, "fixed")
            if before["unintended_contact"]:
                add("contact")
            if not T.family(row, "fixed")["trigger"]:
                add("unchanged")
                continue

            def hit(k):
                return T.events(row, k)["within_5"]

            if hit("fixed") and not hit("guarded"):
                add("regression")
            for k in ("guarded", "fine", "limited", "coarse"):
                y = T.selected(row, k)
                if T.events(row, k)["changed"] and not y["verified"]:
                    add("turn_failure", int(k == "guarded"))
            old = before["error_mm"]
            if not hit("fixed"):
                for k in ("guarded", "fine", "limited"):
                    if hit(k):
                        add(
                            k + "_gain",
                            (old if old is not None else 50)
                            - T.selected(row, k)["error_mm"],
                        )
            if hit("fine") and not hit("guarded"):
                add("guard_refusal")
            if not hit("guarded") and not hit("fine"):
                add("still_missed", old or 0)
    used = set()
    for kind, values in found.items():
        if kind == "unchanged" and found["guarded_gain"]:
            continue
        for _, part, row in sorted(values, key=lambda x: -x[0]):
            if row["scene"]["seed"] not in used:
                used.add(row["scene"]["seed"])
                yield kind, part, row["index"], row
                break


def example(folder, kind, part, index, expected, b, pilot, verify):
    item = T.fixture(part, index, pilot)
    row, (scene, calls, views) = T.evaluate(part, index, b, pilot)
    T.vector(row)
    if expected is not None and canonical(row) != canonical(expected):
        raise ValueError("changed physical wrist trial")
    name = f"wrist-{part}-{index}"
    n = scene.source.frames
    spec, rgb, z = views
    seen = recording.prepare(spec, rgb, z)
    pictures = demo.views(
        folder,
        name,
        seen,
        n,
        rgb,
        z,
        b.bundle.model,
        verify,
        shifted=sensors.perturb(item, z, 0.25) if n == 9 else None,
    )
    stream = name + "-capture"
    sha = capture(folder / stream, views, verify)
    q = row["evidence"]["marker_mm"]
    marker = np.array(DESTINATION) + np.r_[q, 0.0] * 0.001
    indices = {}
    traces = []
    domains = []
    for method, d in calls.items():
        indices[method] = None
        if d is None:
            continue
        result = T.selected(row, method)
        previous = next(
            (i for i, v in enumerate(traces) if v["result"] == result), None
        )
        if previous is not None:
            indices[method] = previous
            continue
        turn = result["turn"]
        diagram = next((i for i, v in enumerate(domains) if v["turn"] == turn), None)
        if diagram is None and scene.poses:
            space = R.P.domain(d, scene.poses, scene.obstacles)
            diagram = len(domains)
            domains.append(
                dict(
                    turn=turn,
                    axes=R.C.axes(d).tolist(),
                    disks_mm=space.disks.tolist(),
                    forbidden_xyxy_mm=space.boxes.tolist(),
                    supported=space.supported,
                    margin_mm=R.P.MARGIN,
                )
            )
        trace, impact = (
            demo.replay(item, d, result["transfer"])
            if result["mechanical"]
            else ([], None)
        )
        if result["verified"]:
            real = np.array(trace[-1]["load_m"])[:2]
            if (
                abs(np.linalg.norm(real - marker[:2]) * 1000 - result["error_mm"])
                > 1e-7
            ):
                raise ValueError("different physical release")
        indices[method] = len(traces)
        traces.append(dict(result=result, domain=diagram, trace=trace, impact=impact))
    record = dict(
        format="free-heading-episode-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        orientation_free=True,
        part=part,
        index=index,
        id=name,
        kind=kind,
        scene=row["scene"],
        radius_m=0.005,
        marker_m=marker.tolist(),
        marker_world_mm=q,
        views=pictures,
        evidence=row["evidence"],
        indices=indices,
        branches=traces,
        domains=domains,
        capture_folder=stream,
        capture_sha256=sha,
        **demo.frame(item),
    )
    file = name + ".json"
    return dict(
        id=name,
        kind=kind,
        file=file,
        sha256=recording.save(folder / file, canonical(record) + b"\n", verify),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.G.arguments(p)
    p.add_argument("output", type=Path)
    p.add_argument("--part", choices=("matched", "appearance"))
    p.add_argument("--index", type=int)
    a = p.parse_args()
    cv.setNumThreads(1)
    b = R.E.Readers.load()
    if a.part is None and a.index is None:
        options = select(a.root, b, a.pilot)
    elif a.part is not None and a.index is not None:
        expected = next(T.repository(a.root, a.part, b, a.pilot).read(index=a.index))[0]
        options = [("requested", a.part, a.index, expected)]
    else:
        p.error("specify a part with its index")
    entries = [example(a.output, *args, b, a.pilot, a.verify) for args in options]
    data = dict(
        format="free-heading-episodes-v1",
        approval=False,
        scope="synthetic",
        pilot=a.pilot,
        episodes=entries,
    )
    print(
        recording.save(a.output / "index.json", canonical(data) + b"\n", a.verify),
        [v["id"] for v in entries],
    )


if __name__ == "__main__":
    main()
