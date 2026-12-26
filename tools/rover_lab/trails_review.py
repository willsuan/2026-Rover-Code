"""Replay the original and reduced stereo readers against exactly the same exposures."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

import post_dataset
import rate_review as drive
import stereo_replay
import visual_review
import window_review as W
from rover_replay.records import canonical, digest
from stereo_odometry import descriptors, motion, pipeline, refine, sparse
from stereo_odometry.trails import scale
from stereo_odometry.window import (
    bundle,
    capture,
    fast,
    landmarks,
    native,
    stream,
    tracker,
)
from stereo_quality import data
from study_io import opencv
from visual_motion import imu


NAMES = ("reference", "reduced")


def step(observer, i, slot, mount):
    old = getattr(observer, "attempts", 0), getattr(observer, "substitutions", 0)
    result = observer.update(
        i, slot.exposure_ns, slot.image, bound_ns=slot.bound_ns, loss=slot.reason
    )
    pair = result.pair
    h = None
    if pair is not None:
        h = digest(capture.pack(pair.tracks).astype("<f8", copy=False).tobytes())
    return dict(
        reason=result.reason or None,
        accepted=result.accepted,
        tracks=result.tracks,
        observations=h,
        retry=getattr(observer, "attempts", 0) > old[0],
        switched=getattr(observer, "substitutions", 0) > old[1],
        **W.describe(result, mount),
    )


def difference(a, b):
    """Disagreement between optical increments, in the same previous frame."""
    if not (a["accepted"] and b["accepted"]):
        return None
    x, y = (np.asarray(r["optical"]["rolling"]) for r in (a, b))
    rotation = x[:3, :3].T @ y[:3, :3]
    return dict(
        translation_m=float(np.linalg.norm(x[:3, 3] - y[:3, 3])),
        rotation_rad=float(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))),
    )


def spans(blocks, names):
    connected = []
    for row in blocks:
        if not all(row[k]["accepted"] for k in names):
            continue
        i = row["index"]
        if not connected or connected[-1]["last"] != i - 1:
            connected.append(dict(first=i - 1, last=i))
        connected[-1]["last"] = i
    return connected


def counts(blocks, name):
    values = [b[name] for b in blocks]
    return dict(
        connected=spans(blocks, [name]),
        accepted=sum(b["accepted"] for b in values),
        refused=dict(Counter(b["reason"] for b in values if not b["accepted"])),
        retries=sum(b["retry"] for b in values),
        substitutions=sum(b["switched"] for b in values),
        fallback=dict(
            Counter(
                b["window"]["fallback"]
                for b in values
                if b["window"] and b["window"]["fallback"]
            )
        ),
    )


def agreement(blocks):
    rows = [b["difference"] for b in blocks if b["difference"] is not None]
    out = dict(
        connected=spans(blocks, NAMES),
        both=len(rows),
        neither=sum(
            not (b["reference"]["accepted"] or b["reduced"]["accepted"]) for b in blocks
        ),
    )
    for k in NAMES:
        out[k + "_only"] = [
            b["index"] for b in blocks if b[k]["accepted"] and b["difference"] is None
        ]
    for k in ("translation_m", "rotation_rad"):
        v = [row[k] for row in rows]
        out[k] = (
            dict(
                median=float(np.median(v)),
                p95=float(np.quantile(v, 0.95)),
                maximum=max(v),
            )
            if v
            else None
        )
    return out


def review(root, *, rectified=False):
    import _stereo_patch
    import _stereo_window

    spec, cam, mount, samples, meta = W.inputs(root, rectified)
    opencv.serial()
    cv2.setRNGSeed(86)
    rows = None if mount is None else mount.usable_rows
    readers = dict(
        reference=stream.Reader(
            cam, usable_rows=rows, solver=native.solve, matcher=fast.Recovery
        ),
        reduced=scale.Reader(cam, usable_rows=rows),
    )
    initial, blocks = None, []
    for i, slot in enumerate(samples):
        a, b = (step(readers[k], i, slot, mount) for k in NAMES)
        row = dict(
            index=i,
            taken_ms=slot.taken_ms,
            left_ns=slot.exposure_ns,
            bound_ns=slot.bound_ns,
            frame=slot.frame,
            reference=a,
            reduced=b,
            difference=difference(a, b),
        )
        if i:
            blocks.append(row)
        else:
            initial = row
    if not blocks:
        raise ValueError("need at least two camera opportunities")
    return dict(
        format="stereo-trails-review-1",
        origin=spec["origin"],
        scope="passive-diagnostic",
        approval=False,
        mode="rectified" if rectified else "synchronized",
        camera=spec["serial"],
        camera_frame=spec["frame"],
        calibration=spec["calibration"],
        intrinsics=asdict(cam),
        usable_rows=readers["reference"].rows,
        transforms="previous_from_current_m",
        width=stream.WIDTH,
        ratio=stream.RATIO,
        iterations=stream.ITERATIONS,
        detector=asdict(readers["reduced"].options),
        backend=capture.files(_stereo_window, _stereo_patch),
        code=capture.files(
            scale,
            fast,
            native,
            stream,
            tracker,
            bundle,
            landmarks,
            capture,
            motion,
            descriptors,
            pipeline,
            sparse,
            refine,
            data,
            post_dataset,
            W,
            drive,
            visual_review,
            stereo_replay,
            imu,
        ),
        driver=digest(Path(__file__).read_bytes()),
        opencv=opencv.verify(),
        numpy=np.__version__,
        intervals=len(blocks),
        initial=initial,
        blocks=blocks,
        summary={k: counts(blocks, k) for k in NAMES},
        agreement=agreement(blocks),
        **meta,
    )


def score(root, report, reference):
    """Require a byte-identical replay before accessing the independent survey."""
    doc = review(root)
    expected = canonical(doc) + b"\n"
    with report.open("rb") as f:
        if f.read(len(expected) + 1) != expected:
            raise ValueError("changed stereo comparison")
    ref = drive.read(reference)
    truth = visual_review.reference_for(doc, ref)

    def prefix(name, length):
        info = dict(
            level_from_start=doc["level_from_start"],
            blocks=[x[name] for x in doc["blocks"][:length]],
        )
        return W.prefix(info, "rolling", truth[:length])

    full = {name: prefix(name, len(truth)) for name in NAMES}
    n = min(b["prefix"] for b in full.values())
    common = None
    if n:
        common = {}
        for name in NAMES:
            item = prefix(name, n)
            # A common-prefix endpoint is never labeled a terminal error.
            common[name] = dict(
                mean_m=item["mean_prefix_m"],
                peak_m=item["peak_prefix_m"],
                at_last_shared_m=item["end_m"],
                at_last_shared_rad=item["heading_rad"],
            )
    return dict(
        format="stereo-trails-comparison-1",
        origin=doc["origin"],
        key=doc["key"],
        scope=doc["scope"],
        approval=False,
        review=digest(expected),
        reference=digest(ref),
        intervals=doc["intervals"],
        agreement=doc["agreement"],
        summary=doc["summary"],
        methods=full,
        shared_intervals=n,
        shared=common,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("review", type=Path)
    p.add_argument(
        "--rectified", action="store_true", help="standalone stereo manifest"
    )
    p.add_argument(
        "--reference", type=Path, help="independent synchronized pose survey"
    )
    p.add_argument("--score", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if bool(a.score) != bool(a.reference) or (a.rectified and a.reference):
        p.error("supply --score with --reference on synchronized data only")
    try:
        doc = (
            score(a.recording, a.review, a.reference)
            if a.reference
            else review(a.recording, rectified=a.rectified)
        )
        print(
            drive.save(a.score or a.review, doc, a.verify),
            doc["origin"],
            doc["intervals"],
            doc["agreement"]["both"],
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        OSError,
        RecursionError,
        ImportError,
        BadZipFile,
        cv2.error,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
