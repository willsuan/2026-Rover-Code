"""Require reviewed topic identities, clock bounds and calibrated coordinate frames."""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
from rover_replay.records import identifier, natural, finite, canonical, digest

MS = 1_000_000
IMAGE = "sensor_msgs/msg/Image"
INFO = "sensor_msgs/msg/CameraInfo"
INERTIAL = "sensor_msgs/msg/Imu"
TYPES = dict(left=IMAGE, right=IMAGE, left_info=INFO, right_info=INFO, imu=INERTIAL)
CLOCK = {"offset_ns", "bound_ns", "mapping"}
CONFIG = {
    "format",
    "origin",
    "run",
    "epoch",
    "recorder_offset_ns",
    "serial",
    "calibration",
    "topics",
    "left_frame",
    "right_frame",
    "camera_clock",
    "span",
    "rectified",
}
INERTIAL_CONFIG = {
    "frame",
    "source",
    "calibration",
    "clock",
    "body_from_imu",
    "body_from_optical",
    "usable_rows",
    "axes",
    "units",
    "specific_force",
    "health_evidence",
    "rest_evidence",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def matrix(raw, size, name):
    require(
        type(raw) is list
        and len(raw) == size
        and all(type(x) is list and len(x) == size and finite(*x) for x in raw),
        "invalid " + name,
    )
    a = np.array(raw, dtype=float)
    r = a[:3, :3]
    require(
        np.allclose(r.T @ r, np.eye(3), atol=1.0e-7, rtol=0)
        and np.linalg.det(r) > 0.9999,
        "invalid rotation in " + name,
    )
    if size == 4:
        require(
            np.array_equal(a[3], [0, 0, 0, 1]) and np.linalg.norm(a[:3, 3]) <= 2.0,
            "invalid rigid transform in " + name,
        )
    return a


def offset(n):
    return natural(n, -(2**63))


@dataclass(frozen=True)
class Clock:
    offset_ns: int
    bound_ns: int
    mapping: str

    @classmethod
    def read(cls, doc):
        require(type(doc) is dict and set(doc) == CLOCK, "clock fields")
        return cls(
            offset(doc["offset_ns"]),
            natural(doc["bound_ns"], 0, 2 * MS),
            identifier(doc["mapping"]),
        )

    def convert(self, stamp):
        return natural(natural(stamp, 1) + self.offset_ns, 1)


class Profile:
    def __init__(self, doc):
        require(
            type(doc) is dict
            and set(doc) in (CONFIG, CONFIG | {"imu"})
            and doc["format"] == "ros2-stereo-input-1"
            and doc["origin"] in ("synthetic", "recorded")
            and doc["rectified"] is True,
            "expected confirmed rectified stereo profile",
        )
        self.doc = doc
        self.key = digest(canonical(doc))
        self.origin = doc["origin"]
        self.run = identifier(doc["run"])
        self.epoch = natural(doc["epoch"], 1)
        self.recorder = offset(doc["recorder_offset_ns"])
        self.serial = identifier(doc["serial"])
        self.calibration = identifier(doc["calibration"])
        self.span = natural(doc["span"], 1, 2048)
        self.camera = Clock.read(doc["camera_clock"])
        self.imu = None
        self.frames = {}
        for side in ("left", "right"):
            self.frames[side] = self.frames[side + "_info"] = identifier(
                doc[side + "_frame"]
            )
        require(
            self.frames["left"] != self.frames["right"],
            "distinct optical frames required",
        )
        if "imu" in doc:
            h = doc["imu"]
            require(
                type(h) is dict
                and set(h) == INERTIAL_CONFIG
                and h["axes"] == "forward-left-up"
                and h["units"] == "m-radps-mps2"
                and h["specific_force"] is True,
                "expected calibrated IMU with gravity at rest",
            )
            self.frames["imu"] = identifier(h["frame"])
            for key in ("health_evidence", "rest_evidence"):
                identifier(h[key])
            self.imu_source = identifier(h["source"])
            self.imu_calibration = identifier(h["calibration"])
            self.imu = Clock.read(h["clock"])
            self.rotation = matrix(h["body_from_imu"], 3, "body_from_imu")
            self.mount = matrix(h["body_from_optical"], 4, "body_from_optical")
            self.rows = natural(h["usable_rows"], 48, 1536)
        t = doc["topics"]
        require(
            type(t) is dict
            and set(t) == set(self.frames)
            and all(
                type(s) is str
                and len(s) <= 255
                and re.fullmatch(r"(/[a-zA-Z_][a-zA-Z_0-9]*)+", s)
                for s in t.values()
            )
            and len(set(t.values())) == len(t),
            "distinct absolute topic paths required",
        )
        self.topics = {name: key for key, name in t.items()}

    def clock(self, key):
        return self.imu if key == "imu" else self.camera
