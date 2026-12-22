"""Inspect registered depth recordings with an explicit body mask and mount.

Offline diagnostics only. No command, navigation permit or actuator interface.
"""

from __future__ import annotations
import argparse
import json
from io import BytesIO
from pathlib import Path

import numpy as np

from post_dataset import dataset, parse, digest
from perception.post_observation import Camera
from rover_replay.ground import Mount, Footprint, GroundView
from rover_replay.camera import RGBD
from rover_replay.clock import Stamp
from rover_replay.geometry import Pose
from rover_replay.records import Profile, identifier, canonical, seal, natural

MS = 1_000_000


def survey(folder, run, source):
    raw = (folder / "mount.json").read_bytes()
    meta = parse(raw)
    keys = {
        "format",
        "serial",
        "frame",
        "calibration",
        "source_sha256",
        "mask_sha256",
        "survey",
        "pose",
        "camera",
        "height_m",
        "down_rad",
        "roll_rad",
    }
    if (
        set(meta) != keys
        or meta["format"] != "ground-survey-v1"
        or meta["source_sha256"] != source
        or run["format"] != "rectified-axial-metres-v1"
        or "fixture" in run
    ):
        raise ValueError("survey_binding")
    identifier(meta["survey"])
    for k in ("serial", "frame", "calibration"):
        if not isinstance(run[k], str) or not run[k].strip() or meta[k] != run[k]:
            raise ValueError("mount_identity")
    c = Camera(**meta["camera"])
    if c != Camera(*(run[k] for k in ("width", "height", "fx", "fy", "cx", "cy"))):
        raise ValueError("mount_camera")
    m = Mount(
        c,
        Pose(**meta["pose"]),
        meta["height_m"],
        meta["down_rad"],
        meta["roll_rad"],
        meta["calibration"],
    )
    payload = (folder / "occluded.npy").read_bytes()
    if digest(payload) != meta["mask_sha256"]:
        raise ValueError("mount_mask")
    mask = np.load(BytesIO(payload), allow_pickle=False)
    if (
        not isinstance(mask, np.ndarray)
        or mask.shape != (c.height, c.width)
        or mask.dtype != bool
    ):
        raise ValueError("mount_mask")
    return m, mask, digest(raw), meta["survey"]


def inspect(source, calibration):
    run, source_hash, rows = dataset(source)
    mount, hidden, binding, survey_id = survey(calibration, run, source_hash)
    profile = Profile.read()
    observer = GroundView(mount, natural(run["epoch"], 1), profile)
    body = Footprint()
    records = []
    last_ready = -1
    blocked = False
    c = mount.camera
    for i, (row, raw, frame_hash) in enumerate(rows, 1):
        if row.get("depth_sha256", frame_hash) != frame_hash:
            raise ValueError("changed_depth")
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            gray, depth = z["gray"], z["z_m"]
        if (
            gray.shape != hidden.shape
            or gray.dtype != np.uint8
            or depth.shape != hidden.shape
            or depth.dtype not in (np.float32, np.float64)
        ):
            raise ValueError("ground_recording")
        depth[hidden] = np.nan
        a, b, t, bound = (
            natural(row[k])
            for k in ("image_ns", "depth_ns", "use_ns", "clock_bound_ns")
        )
        record = dict(
            sample=row["sample"],
            frame_sha256=frame_hash,
            left_ns=a,
            depth_ns=b,
            ready_ns=t,
            clock_bound_ns=bound,
        )
        try:
            if row["epoch"] != run["epoch"] or t < last_ready:
                blocked = True
            if blocked:
                raise ValueError("ground_reset")
            last_ready = t
            error = (bound + MS - 1) // MS
            now = (t + MS - 1) // MS
            if not (
                min(a, b) > 0
                and max(a, b) <= t
                and abs(a - b) + bound <= 10 * MS
                and error <= profile.sync_error_ms
            ):
                raise ValueError("ground_timing")
            if row["frame"] != run["frame"]:
                raise ValueError("ground_frame")
            f = RGBD(
                Stamp(row["epoch"], a // MS, error),
                Stamp(row["epoch"], b // MS, error),
                i,
                row["calibration"],
                c,
                gray,
                depth,
            )
            patch = observer.consume(now, f)
            if row.get("reason") is not None or patch.reason:
                raise ValueError(row.get("reason") or patch.reason)
            record.update(
                status="INSPECTED",
                plane=patch.plane,
                points=patch.points,
                forward_m=patch.forward(body),
                counts=np.bincount(patch.grid.ravel(), minlength=4).tolist(),
                grid_sha256=digest(patch.cells),
                cells=patch.grid.tolist(),
            )
        except ValueError as e:
            record.update(status="REFUSED", reason=str(e), forward_m=0.0)
        records.append(record)
    return dict(
        scope="recorded-ground-inspection",
        origin=run.get("origin", "unverified"),
        clock="recorder_ready_only",
        run=run["run"],
        source_sha256=source_hash,
        survey_sha256=binding,
        survey=survey_id,
        footprint="fixture",
        records=records,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("survey", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    data = inspect(a.source, a.survey)
    seal(a.output, canonical(data) + b"\n")
    print(
        json.dumps(
            {
                name: sum(r["status"] == name for r in data["records"])
                for name in ("INSPECTED", "REFUSED")
            }
        )
    )
