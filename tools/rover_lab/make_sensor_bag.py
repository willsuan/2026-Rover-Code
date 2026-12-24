"""Serialize a simulated drive to an isolated ROS 2 SQLite bag for reader tests."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore

from rover_replay.records import parse
from sensor_bag.profile import TYPES, MS

STORE = get_typestore(Stores.ROS2_HUMBLE)
MSG = STORE.types
RECORDER = 1_800_000_000_000_000_000
CAMERA = RECORDER - 13 * MS
BODY = RECORDER + 5 * MS
ROT = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
DUMMY = "std_msgs/msg/String"


def profile(spec, body):
    return dict(
        format="ros2-stereo-input-1",
        origin="synthetic",
        run=spec["run"],
        epoch=spec["epoch"],
        serial=spec["serial"],
        calibration=spec["calibration"],
        left_frame=spec["frame"],
        right_frame="right-optical",
        span=spec["camera"]["span"],
        rectified=True,
        topics={k: "/virtual/" + k for k in TYPES},
        recorder_offset_ns=-RECORDER,
        camera_clock=dict(
            offset_ns=-CAMERA, bound_ns=300_000, mapping="fixture-rig-clock"
        ),
        imu=dict(
            source=body["source"],
            calibration=body["calibration"],
            frame="rotated-imu",
            clock=dict(offset_ns=-BODY, bound_ns=100_000, mapping="fixture-rate-clock"),
            body_from_imu=ROT.tolist(),
            body_from_optical=body["body_from_optical"],
            usable_rows=body["usable_rows"],
            axes="forward-left-up",
            units="m-radps-mps2",
            specific_force=True,
            health_evidence="fixture-sensor",
            rest_evidence="fixture-rest",
        ),
    )


def header(t, frame):
    when = MSG["builtin_interfaces/msg/Time"](*divmod(t, 1_000_000_000))
    return MSG["std_msgs/msg/Header"](when, frame)


def image(t, frame, a):
    h, w = a.shape
    pixels = np.pad(a, ((0, 0), (0, 4)), constant_values=173)
    return MSG[TYPES["left"]](
        header(t, frame), h, w, "mono8", 0, w + 4, pixels.reshape(-1)
    )


def info(t, frame, camera, right):
    f = camera["f_px"]
    cx = camera["cx_px"] + (camera["offset_px"] if right else 0)
    k = np.array([[f, 0, cx], [0, f, camera["cy_px"]], [0, 0, 1]], dtype="f8")
    p = np.column_stack((k, [-f * camera["baseline_m"] if right else 0.0, 0.0, 0.0]))
    raw = k.copy()
    raw[0, 0] += 8.0
    roi = MSG["sensor_msgs/msg/RegionOfInterest"](0, 0, 0, 0, False)
    return MSG[TYPES["left_info"]](
        header(t, frame),
        camera["height"],
        camera["width"],
        "plumb_bob",
        np.zeros(5),
        raw.ravel(),
        np.eye(3).ravel(),
        p.ravel(),
        0,
        0,
        roi,
    )


def gyro(t, frame, omega, acceleration):
    def vec(x):
        return MSG["geometry_msgs/msg/Vector3"](*(ROT.T @ x))

    q = MSG["geometry_msgs/msg/Quaternion"](0.0, 0.0, 0.0, 1.0)
    inactive = np.zeros(9)
    inactive[0] = -1.0
    return MSG[TYPES["imu"]](
        header(t, frame),
        q,
        inactive,
        vec(omega),
        np.eye(3).ravel() * 1.0e-6,
        vec(acceleration),
        np.eye(3).ravel() * 1.0e-4,
    )


def events(arrays):
    body = parse(arrays["body.json"])
    spec = parse(arrays["frames/run.json"])
    p = profile(spec, body)
    up = np.array(body["up_at_rest"])
    acceleration = up * (9.80665 / np.linalg.norm(up))
    records = []
    for row in body["gyro"]:
        t = row["taken"]["ms"] * MS
        msg = gyro(BODY + t + 75_000, p["imu"]["frame"], row["rad_s"], acceleration)
        records.append(("imu", RECORDER + t + 2 * MS, msg))
    for item in spec["observations"]:
        with np.load(
            io.BytesIO(arrays["frames/" + item["file"]]), allow_pickle=False
        ) as pair:
            for key, lag, offset in [("left", 7, 0), ("right", 5, 200_000)]:
                frame = p[key + "_frame"]
                t = item[key + "_ns"]
                stamp = CAMERA + t + offset
                records.append(
                    (key, RECORDER + t + lag * MS, image(stamp, frame, pair[key]))
                )
                records.append(
                    (
                        key + "_info",
                        RECORDER + t + (lag + 1) * MS,
                        info(stamp, frame, spec["camera"], key == "right"),
                    )
                )
    return p, records


def record(path, records, *, omit=(), extra=True):
    with Writer(path, version=8) as writer:
        conns = {
            k: writer.add_connection("/virtual/" + k, v, typestore=STORE)
            for k, v in TYPES.items()
            if k not in omit
        }
        if extra:
            other = writer.add_connection("/virtual/unrelated", DUMMY, typestore=STORE)
            writer.write(
                other, RECORDER, STORE.serialize_cdr(MSG[DUMMY]("excluded"), DUMMY)
            )
        for k, t, m in sorted(records, key=lambda e: e[1]):
            if k not in omit:
                writer.write(conns[k], t, STORE.serialize_cdr(m, TYPES[k]))


def create(dest, index=357, variant="clean", layout="none", blocks=50):
    import make_visual_fixture as scene

    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    arrays = scene.specimen(index, variant, layout, blocks=blocks)
    p, records = events(arrays)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / "example"
        root.mkdir()
        record(root / "bag", records)
        (root / "rig.json").write_text(json.dumps(p, indent=2) + "\n", encoding="utf-8")
        for key in ("rates.json", "reference.json"):
            (root / key).write_bytes(arrays[key])
        root.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--index", type=int, default=357)
    parser.add_argument(
        "--variant", choices=["clean", "gap", "soft", "bands", "dust"], default="clean"
    )
    parser.add_argument("--layout", choices=["none", "six"], default="none")
    args = parser.parse_args()
    create(args.out, args.index, args.variant, args.layout)
