"""First pass for timing and calibration. Keep no image buffers in memory between rows."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

from perception.post_frames import gray_image
from rover_replay.records import canonical, natural, digest
from stereo_quality.data import Stereo
from .profile import MS, TYPES, IMAGE, INFO, require

SEC = 1_000 * MS
# This is a short acquisition tool. Use separate segments for separate trials.
MAX_SAMPLES = 2_400
MAX_INERTIAL = 20_000
MAX_PAYLOAD = {IMAGE: 16 << 20, INFO: 64 << 10, TYPES["imu"]: 4096}


def catalog(path):
    """Inspect connection metadata without deserializing any message."""
    with Reader(path) as reader:
        output = [
            dict(
                topic=c.topic,
                type=c.msgtype,
                count=c.msgcount,
                encoding=c.ext.serialization_format,
            )
            for c in reader.connections
            if c.msgtype in TYPES.values()
        ]
    return dict(
        format="sensor-topics-1",
        connections=sorted(output, key=lambda x: (x["topic"], x["type"])),
    )


def messages(path, profile):
    store = get_typestore(Stores.ROS2_HUMBLE)
    with Reader(path) as reader:
        choices = [c for c in reader.connections if c.topic in profile.topics]
        require(
            len(choices) == len(profile.topics)
            and {c.topic for c in choices} == set(profile.topics)
            and all(
                c.msgtype == TYPES[profile.topics[c.topic]]
                and c.ext.serialization_format == "cdr"
                for c in choices
            ),
            "expected one CDR connection of the correct type per chosen topic",
        )
        previous = -1
        for c, receipt, data in reader.messages(connections=choices):
            require(natural(receipt, 1) >= previous, "recorder clock reversed")
            previous = receipt
            require(0 < len(data) <= MAX_PAYLOAD[c.msgtype], "message size limit")
            key = profile.topics[c.topic]
            yield key, receipt, data, store.deserialize_cdr(data, c.msgtype)


@dataclass(frozen=True)
class Event:
    time: int
    ready: int
    payload: str

    @classmethod
    def read(cls, p, key, receipt, blob, msg):
        require(msg.header.frame_id == p.frames[key], "unexpected frame for " + key)
        stamp = msg.header.stamp
        t = natural(stamp.sec) * SEC + natural(stamp.nanosec, 0, SEC - 1)
        return cls(
            p.clock(key).convert(t), natural(receipt + p.recorder, 1), digest(blob)
        )


@dataclass(frozen=True)
class Lens:
    width: int
    height: int
    focal: float
    cx: float
    cy: float
    tx: float
    calibration: str

    @classmethod
    def read(cls, m):
        roi = m.roi
        require(
            not any([roi.x_offset, roi.y_offset, roi.width, roi.height, roi.do_rectify])
            and m.binning_x in (0, 1)
            and m.binning_y in (0, 1),
            "cropped or binned optical mode",
        )
        k = np.asarray(m.k).reshape(3, 3)
        r = np.asarray(m.r).reshape(3, 3)
        proj = np.asarray(m.p).reshape(3, 4)
        f, cx, tx, cy = map(float, (proj[0, 0], proj[0, 2], proj[0, 3], proj[1, 2]))
        require(
            np.isfinite(k).all()
            and np.isfinite(m.d).all()
            and np.isfinite(proj).all()
            and min(k[0, 0], k[1, 1]) > 0
            and np.allclose(k[2], [0, 0, 1], atol=1e-7, rtol=0)
            and np.isfinite(r).all()
            and np.allclose(r.T @ r, np.eye(3), atol=1e-6, rtol=0)
            and np.linalg.det(r) > 0.9999,
            "invalid intrinsic or rectification calibration",
        )
        require(
            f > 0
            and np.allclose(
                proj, [[f, 0, cx, tx], [0, f, cy, 0], [0, 0, 1, 0]], rtol=0, atol=1e-7
            ),
            "expected horizontal rectified projection with square pixels",
        )
        fingerprint = digest(
            canonical(
                [
                    m.distortion_model,
                    m.d.tolist(),
                    m.k.tolist(),
                    m.r.tolist(),
                    m.p.tolist(),
                ]
            )
        )
        return cls(m.width, m.height, f, cx, cy, tx, fingerprint)


def calibration(left, right, span):
    require(
        (left.width, left.height) == (right.width, right.height)
        and left.tx == 0
        and right.tx < 0
        and abs(left.focal - right.focal) <= 1.0e-7
        and abs(left.cy - right.cy) <= 1.0e-7,
        "projection pair has incompatible intrinsics, sign or baseline",
    )
    camera = Stereo(
        left.width,
        left.height,
        left.focal,
        left.cx,
        left.cy,
        right.cx - left.cx,
        -right.tx / right.focal,
        span,
    )
    require(camera.width >= ((span + 15) // 16) * 16 + 16, "disparity span too wide")
    return camera


def inertial(msg):
    values = []
    for name in ("angular_velocity", "linear_acceleration"):
        cov = getattr(msg, name + "_covariance")
        require(
            np.isfinite(cov).all() and np.all(cov[::4] >= 0), "unavailable IMU " + name
        )
        u = getattr(msg, name)
        xyz = np.array([u.x, u.y, u.z], dtype=float)
        require(np.isfinite(xyz).all(), "nonfinite IMU " + name)
        values.append(xyz)
    return np.stack(values)


def quantiles(values):
    if not len(values):
        return None
    arr = np.asarray(values, dtype=np.int64)
    return dict(
        min=int(arr.min()),
        median=float(np.median(arr)),
        p95=float(np.percentile(arr, 95)),
        max=int(arr.max()),
    )


class Run:
    def __init__(self, profile):
        self.p = profile
        self.events = {k: [] for k in profile.frames}
        self.values = []
        self.lens = {}
        self.modes = {}
        self.camera = None
        self._id = sha256()

    def add(self, key, receipt, blob, msg):
        current = Event.read(self.p, key, receipt, blob, msg)
        group = self.events[key]
        require(
            len(group) < (MAX_INERTIAL if key == "imu" else MAX_SAMPLES),
            "segment the recording",
        )
        require(
            not group or current.time > group[-1].time,
            "duplicate or reversed timestamp on " + key,
        )
        require(
            current.ready >= current.time + self.p.clock(key).bound_ns,
            "unproven acquisition before receipt on " + key,
        )
        if key == "imu":
            self.values.append(inertial(msg))
        elif TYPES[key] == IMAGE:
            require(
                128 <= msg.width <= 2048 and 80 <= msg.height <= 1536,
                "image resolution",
            )
            # Validate every stride and conversion, including unselected frames.
            gray_image(msg)
            mode = (msg.width, msg.height, msg.encoding)
            require(
                self.modes.setdefault(key, mode) == mode,
                "image encoding or size changed",
            )
        else:
            lens = Lens.read(msg)
            require(
                self.lens.setdefault(key, lens) == lens, "calibration changed on " + key
            )
        group.append(current)
        self._id.update(
            canonical([key, current.time, current.ready, current.payload]) + b"\n"
        )

    def finish(self):
        for key, events in self.events.items():
            require(events, "no messages on " + key)
        self.camera = calibration(
            self.lens["left_info"], self.lens["right_info"], self.p.span
        )
        for mode in self.modes.values():
            require(
                mode[:2] == (self.camera.width, self.camera.height),
                "camera and image dimensions differ",
            )
        if self.p.imu:
            require(self.p.rows <= self.camera.height, "crop exceeds image")
        return self

    @property
    def identity(self):
        return self._id.hexdigest()

    def summary(self):
        return dict(
            selected_sha256=self.identity,
            profile_sha256=self.p.key,
            profile=self.p.doc,
            camera=asdict(self.camera),
            modes=self.modes,
            lens={k: asdict(v) for k, v in self.lens.items()},
            channels={
                k: dict(
                    count=len(g),
                    first_ns=g[0].time,
                    last_ns=g[-1].time,
                    lag_ns=quantiles([u.ready - u.time for u in g]),
                    period_ns=quantiles([b.time - a.time for a, b in zip(g, g[1:])]),
                )
                for k, g in self.events.items()
            },
        )


def collect(path, profile):
    result = Run(profile)
    for row in messages(path, profile):
        result.add(*row)
    return result.finish()
