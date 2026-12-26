"""Sensor boundary. Accept only issued requests, completed gyro blocks and scheduled images."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from ground_motion import native, online as dual
from keyframe_motion import online as keyframe, profile as earlier
from precision_motion import online as precision, profile
from progress_response import profile as progress
from rover_replay import local_motion
from rover_replay.records import natural
from visual_motion import imu, fusion, online as stereo, profile as legacy

ARMS = ("precision", "targeted", "keyframe", "local", "targeted_native", "incumbent")
SPARSE = ("precision", "keyframe")
DUAL = ("targeted", "targeted_native")


@lru_cache(maxsize=1)
def models():
    return (
        profile.load().reader,
        earlier.load().reader,
        progress.load().observer,
        legacy.load(),
    )


def scheduled(arm, index):
    return arm != "local" and (arm not in SPARSE or index % 2 == 0)


def eyes(pair):
    return (None, None) if pair is None else (pair.left, pair.right)


def position(p):
    return np.array([p.x, p.y, p.yaw])


@dataclass(frozen=True)
class Sample:
    pose: np.ndarray
    speed: np.ndarray
    used: bool


class Observer:
    def __init__(self, arm, up, first):
        if arm not in ARMS or (arm == "local" and first is not None):
            raise ValueError("invalid camera assignment")
        self.arm = arm
        self.attitude = imu.Attitude(up)
        self.prior = local_motion.Reader("none")
        self.next_index = 1
        self.failed = False
        selected, old, targeted, (network, mount) = models()
        if arm == "precision":
            self.sensor = precision.Tracker(selected, up, first)
        elif arm == "keyframe":
            self.sensor = keyframe.Tracker(up, first, old)
        elif arm in DUAL:
            self.sensor = dual.Stream(
                targeted, up, *eyes(first), geometry=native.Native
            )
        elif arm == "incumbent":
            self.sensor = stereo.Track(
                "none", fusion.PRIMARY, mount, up, first, network
            )

    def update(self, i, commands, rates, frame):
        if self.failed:
            raise ValueError("aborted motion history")
        self.failed = True
        if (
            natural(i, 1, local_motion.MAX_BLOCKS) != self.next_index
            or (not scheduled(self.arm, i) and frame is not None)
            or type(commands) is not np.ndarray
            or commands.shape != (5, 2)
            or commands.dtype.kind != "f"
            or not np.isfinite(commands).all()
            or np.max(np.abs(commands)) > 1.20001
        ):
            raise ValueError("invalid controller observation")
        omega = float(np.float32(self.attitude.advance(rates).angle / 0.1))
        prior = self.prior.feed(
            tuple(map(float, commands.mean(0).astype("f4"))), (), omega
        )
        velocity = (prior.forward, prior.lateral)
        pose = position(prior.pose)
        used = False
        if self.arm in SPARSE:
            value = self.sensor.update(i, commands, rates, frame)
            value = value[0] if self.arm == "precision" else value
            if not np.array_equal(value.prior, pose):
                raise ValueError("different inertial prior")
            pose = value.pose
            used = value.reason == "updated"
        elif self.arm in DUAL:
            value = self.sensor.update(i, commands, rates, *eyes(frame))
            pose = position(value.pose)
            used = any(value.available)
            if self.arm == "targeted_native":
                velocity = value.velocity
        elif self.arm == "incumbent":
            value = self.sensor.update(i, commands, None, rates, frame).motion
            pose = position(value.pose)
            velocity = value.velocity
            used = not value.missing
        speed = np.asarray([*velocity, omega], dtype="f4")
        if (
            not np.isfinite(pose).all()
            or not np.isfinite(speed).all()
            or abs(pose[2] - prior.pose.yaw) > 1e-10
        ):
            raise ValueError("invalid sensor estimate")
        self.next_index += 1
        self.failed = False
        return Sample(pose, speed, bool(used))
