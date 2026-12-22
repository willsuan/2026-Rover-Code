"""Process local rectified pairs into registered axial depth with a timing audit."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from io import BytesIO
import json
import math
from pathlib import Path
import tempfile
import time
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from post_dataset import dataset
from stereo_quality.archives import sha
from stereo_quality.compact import Compact
from stereo_quality.data import Images, Stereo
from stereo_quality.policy import POLICIES, network, screen

MS = 1_000_000
IDENTITY = {"run", "serial", "calibration", "epoch", "frame"}
FIELDS = IDENTITY | {"format", "camera", "observations", "origin"}
BOARD = {"marker_id", "edge_m"}
ROW = {
    "sample",
    "file",
    "epoch",
    "frame",
    "calibration",
    "left_ns",
    "right_ns",
    "ready_ns",
    "clock_bound_ns",
}


def integer(v):
    return type(v) is int and 0 <= v < 2**63


def header(spec):
    if (
        set(spec) not in (FIELDS, FIELDS | BOARD)
        or spec["format"] != "rectified-stereo-v1"
        or spec["origin"] not in ("recorded", "synthetic")
    ):
        raise ValueError("stereo_format")
    if (
        any(
            not isinstance(spec[key], str) or not spec[key].strip()
            for key in IDENTITY - {"epoch"}
        )
        or not integer(spec["epoch"])
        or not spec["epoch"]
    ):
        raise ValueError("stereo_identity")
    if "marker_id" in spec and not (
        integer(spec["marker_id"])
        and spec["marker_id"] < 50
        and type(spec["edge_m"]) in (float, int)
        and math.isfinite(spec["edge_m"])
        and 0 < spec["edge_m"] <= 2
    ):
        raise ValueError("stereo_marker")
    return Stereo(**spec["camera"])


class Timeline:
    """A reset latches for the remaining recording. Count every refusal."""

    def __init__(self, spec):
        self.spec = spec
        self.previous = (-1, -1, -1)
        self.blocked = False

    def check(self, row):
        if set(row) != ROW or not all(
            integer(row[k])
            for k in ("epoch", "left_ns", "right_ns", "ready_ns", "clock_bound_ns")
        ):
            raise ValueError("stereo_record")
        left, right, now, bound = (
            row[k] for k in ("left_ns", "right_ns", "ready_ns", "clock_bound_ns")
        )
        a, b, c = self.previous
        if (
            row["epoch"] != self.spec["epoch"]
            or now < c
            or (0 < left < a)
            or (0 < right < b)
        ):
            self.blocked = True
        if self.blocked:
            return "clock_reset"
        self.previous = max(left, a), max(right, b), now
        if any(self.spec[k] != row[k] for k in ("frame", "calibration")):
            return "stereo_identity"
        if min(left, right) == 0:
            return "missing_exposure"
        if max(left, right) > now:
            return "future"
        if left == a or right == b:
            return "repeat"
        if abs(left - right) + bound > 2 * MS:
            return "skew"
        if now - min(left, right) + bound >= 200 * MS:
            return "expired"
        return None


def decode(payload, camera):
    # Decode the exact bytes hashed by post_dataset.
    limit = camera.width * camera.height + 4096
    with ZipFile(BytesIO(payload)) as z:
        if sorted(z.namelist()) != ["left.npy", "right.npy"] or any(
            f.file_size > limit for f in z.infolist()
        ):
            raise ValueError("stereo_arrays")
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        return Images(camera, data["left"], data["right"])


def replay(
    source: Path,
    dest: Path,
    mode="block",
    folder=None,
    *,
    compact=False,
    parallel=False,
    strips=False,
):
    if dest.exists() or mode not in POLICIES:
        raise ValueError("stereo_output")
    if strips and mode != "block":
        raise ValueError("unsupported_strips")
    parallel = parallel or strips
    spec, source_hash, items = dataset(source)
    cam = header(spec)
    timeline = Timeline(spec)
    model = network(folder) if folder is not None else None
    cv.setNumThreads(1)
    if compact and model is None:
        raise ValueError("compact_requires_model")
    scorer = Compact(model[0]) if compact else None
    meta = {k: spec[k] for k in sorted((IDENTITY | BOARD) & spec.keys())}
    meta.update(
        format="rectified-axial-metres-v1",
        origin=spec["origin"],
        width=cam.width,
        height=cam.height,
        fx=cam.f_px,
        fy=cam.f_px,
        cx=cam.cx_px,
        cy=cam.cy_px,
        observations=[],
    )
    meta["method"] = dict(
        format=spec["format"],
        source_sha256=source_hash,
        mode=mode,
        compact=compact,
        parallel=parallel,
        strips=strips,
        cycle_px=1.0,
        model_sha256=model[1]["model"] if model else None,
        model_metadata_sha256=sha(folder / "confidence.json") if model else None,
        threshold=model[1]["thresholds"][mode] if model else None,
        opencv=cv.__version__,
        numpy=np.__version__,
        time_basis="recorder_ready_only",
    )
    audit = []
    dest.parent.mkdir(parents=True, exist_ok=True)
    context = (
        ThreadPoolExecutor(max_workers=3 if strips else 1)
        if parallel
        else nullcontext()
    )
    with context as worker, tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        root = Path(temp)
        for i, (row, payload, digest) in enumerate(items):
            reason = timeline.check(row)
            images = decode(payload, cam)
            duration = None
            if reason is None:
                start = time.perf_counter_ns()
                estimate = screen(
                    images, mode, model, worker=worker, compact=scorer, strips=strips
                )
                duration = time.perf_counter_ns() - start
                z = estimate.axial_m
                if not estimate.accepted.any():
                    reason = "no_matches"
            else:
                z = np.full(cam.shape, np.nan, np.float32)
            fname = f"pair-{i:06}.npz"
            np.savez(root / fname, gray=images.left, z_m=z)
            out = dict(
                sample=row["sample"],
                file=fname,
                epoch=row["epoch"],
                frame=row["frame"],
                calibration=row["calibration"],
                image_ns=row["left_ns"],
                depth_ns=min(row["left_ns"], row["right_ns"]),
                use_ns=row["ready_ns"],
                clock_bound_ns=row["clock_bound_ns"],
                right_ns=row["right_ns"],
                reason=reason,
                pair_sha256=digest,
                depth_sha256=sha(root / fname),
                points=int(np.isfinite(z).sum()),
            )
            meta["observations"].append(out)
            audit.append(
                dict(
                    sample=row["sample"],
                    reason=reason,
                    pixels=out["points"],
                    inference_ns=duration,
                )
            )
        (root / "run.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        result = dict(
            run_sha256=sha(root / "run.json"),
            records=len(audit),
            with_depth=sum(k["pixels"] > 0 for k in audit),
            timings=audit,
        )
        (root / "benchmark.json").write_text(
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        root.rename(dest)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=POLICIES, default="block")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--strips", action="store_true")
    a = parser.parse_args()
    print(
        json.dumps(
            replay(
                a.source,
                a.output,
                a.mode,
                a.model,
                compact=a.compact,
                parallel=a.parallel,
                strips=a.strips,
            ),
            allow_nan=False,
        )
    )
