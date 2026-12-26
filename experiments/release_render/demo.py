"""Preserve the original film selections and show exact paired depth changes."""

from __future__ import annotations
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest
from optical_release import demo as O, reader as R
from release_mixture import reader as M

from . import trial as T, score as S, fit


def selected(group, label):
    if T.mixed(group):
        return (T.T.BLIND,)
    return dict(
        displaced=("settled", "pulse"),
        misleading=("settled", "both_shift"),
        ambiguous=("settled",),
        stuck=("stuck",),
        slip_stop=("slip",),
    )[label]


def changes(folder, old, new, verify):
    """Per-pixel count of changed exposures above 1 mm in the five samples."""
    files = {}
    for i, (x, y) in enumerate(zip(old, new, strict=True)):
        different = (np.isfinite(x) != np.isfinite(y)) | (np.abs(x - y) > 0.001)
        image = (different.sum(axis=0) * 51).astype(np.uint8)
        ok, blob = cv.imencode(".png", image)
        if not ok:
            raise ValueError("depth discrepancy preview")
        name = f"changed-{i}.png"
        files[name] = R.save(folder / name, blob.tobytes(), verify)
    return files


def example(folder, group, expected, label, b, pilot, limits, distribution, verify):
    i = expected["index"]
    item, payload = T.evaluate(expected["original"], group, b, pilot, collect=True)
    if canonical(item) != canonical(expected):
        raise ValueError("renderer replay changed a prior measurement")
    old = item["original"]
    new = T.recover(item)
    part = T.part(group)
    name = f"rays-{part}-{i}-{label}"
    goal = old["plan"]["marker_mm"]
    observations = {}
    for key in selected(group, label):
        obs, eyes, original, scalar = payload[key]
        read = new["measurements"][key]
        rec = dict(
            truth=read["truth"],
            identity=read["transfer"],
            jaw=read["jaw"],
            reason=read["reason"],
            times=read["timestamps"],
            bulk_depth_sha256=T.sha(original),
            scalar_depth_sha256=T.sha(scalar),
            bulk=S.note(old, key, b.limits, b.empirical),
            scalar_original_limits=S.note(new, key, b.limits, b.empirical),
            scalar_refitted=S.note(new, key, limits, distribution),
        )
        if scalar is not None:
            stream = name + "-" + key
            path = folder / stream
            capture = O.capture(
                path, stream, eyes, scalar, obs.timestamps(), read["slides"], verify
            )
            previews = O.preview(path, eyes, scalar, verify)
            diffs = changes(path, original, scalar, verify)
            receipt, spec, z = R.load(path)
            view = M.inspect(
                spec["cameras"], z, spec["jaw"], goal, limits, distribution
            )
            if (
                receipt != capture
                or T.sha(z) != read["depth"]
                or view["optical"]["view"]["estimates"]["paired"]
                != read["view"]["estimates"]["paired"]
                or view["optical"]["distance_mm"]
                != rec["scalar_refitted"]["distance_mm"]
                or T.mixed(group)
                and view["empirical"]["position_score"]
                != rec["scalar_refitted"]["position_score"]
            ):
                raise ValueError("scalar capture changed measurement")
            rec.update(
                capture_folder=stream,
                capture_sha256=capture,
                previews=previews,
                changes=diffs,
            )
        observations[key] = rec
    doc = dict(
        format="paired-receiver-film-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        id=name,
        label=label,
        group=group,
        index=i,
        marker_world_mm=goal,
        observations=observations,
    )
    file = name + ".json"
    return dict(
        id=name,
        label=label,
        file=file,
        sha256=R.save(folder / file, canonical(doc) + b"\n", verify),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.O.arguments(p)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    cv.setNumThreads(1)
    b = T.Inputs.load()
    fitted = fit.compute(a.root, b, a.pilot)
    raw = (a.root / "scalar.json").read_bytes()
    if raw != canonical(fitted) + b"\n":
        raise ValueError("changed scalar calibration")
    limits, distribution = fit.model(fitted)
    entries = []
    for group in ("optical_matched", "mixture_matched", "mixture_appearance"):
        rows, _ = T.load(a.root, group, a.pilot, b)
        for info in S.examples(group, rows, b, limits, distribution):
            entries.append(
                example(
                    a.output,
                    group,
                    rows[info["index"]],
                    info["label"],
                    b,
                    a.pilot,
                    limits,
                    distribution,
                    a.verify,
                )
            )
    doc = dict(
        format="paired-receiver-film-examples-v1",
        scope="synthetic",
        approval=False,
        pilot=a.pilot,
        refit=digest(raw),
        episodes=entries,
    )
    print(
        R.save(a.output / "index.json", canonical(doc) + b"\n", a.verify),
        [x["id"] for x in entries],
    )


if __name__ == "__main__":
    main()
