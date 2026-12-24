"""Stationary arrival evidence from camera and motion receipts, with no truth input.

The outcome is a disconnected diagnostic. It cannot issue a drive or light
command. The held state belongs to the caller and always wins.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, replace
import hashlib
import math

import numpy as np

from perception import post_check
from rover_replay.camera import RGBD
from rover_replay.clock import Stamp
from rover_replay.geometry import Footprint, Pose
from rover_replay.horizon import Horizon, Up
from rover_replay.post_lock import PostLock, in_band
from rover_replay.records import Profile, canonical, finite, identifier, natural

PERIOD = 20
SAMPLES = 11
FRAMES = 3
TOO_NEAR = 0.4
TOO_FAR = 1.0


@dataclass(frozen=True)
class Sample:
    run: str
    stamp: Stamp
    pose: Pose
    rates: tuple[float, ...]
    yaw_rate: float
    demand: tuple[float, float]

    def resting(self):
        return (
            len(self.rates) == 6
            and len(self.demand) == 2
            and finite(*self.rates, self.yaw_rate, *self.demand)
            and not any(self.demand)
            and max(map(abs, self.rates)) <= 0.25
            and abs(self.yaw_rate) <= 0.045
        )


@dataclass(frozen=True)
class Packet:
    run: str
    serial: str
    image: RGBD
    up: Up
    received: int

    def fingerprint(self):
        z = self.image
        if (
            z.gray.dtype != np.uint8
            or z.depth.dtype != np.dtype("<f4")
            or z.gray.shape != z.depth.shape
            or z.gray.shape != (z.camera.height, z.camera.width)
        ):
            raise ValueError("registered_pair")
        h = hashlib.sha256(
            canonical(
                [
                    self.run,
                    self.serial,
                    asdict(z.stamp),
                    asdict(z.depth_stamp),
                    z.seq,
                    z.calibration,
                    asdict(z.camera),
                    asdict(self.up),
                ]
            )
        )
        h.update(z.gray.tobytes())
        h.update(z.depth.tobytes())
        return h.hexdigest()


@dataclass(frozen=True)
class Request:
    run: str
    marker: int
    map_xy: tuple[float, float]
    latest: int
    epoch: int
    stop_ms: int
    prior: tuple[float, float] | None = None

    def __post_init__(self):
        identifier(self.run)
        natural(self.marker, 0, 49)
        natural(self.latest, FRAMES)
        natural(self.epoch, 1)
        natural(self.stop_ms, (SAMPLES - 1) * PERIOD)
        if self.prior is not None and (
            len(self.prior) != 2
            or not finite(*self.prior)
            or math.dist(self.prior, self.map_xy) > 0.36
        ):
            raise ValueError("post_prior")
        if len(self.map_xy) != 2 or not finite(*self.map_xy):
            raise ValueError("post_hint")


@dataclass(frozen=True)
class Evidence:
    packets: tuple[Packet, ...]
    receipts: tuple[str, ...]  # independently recorded at the camera
    motion: tuple[Sample, ...]


@dataclass(frozen=True)
class Check:
    reason: str
    seen: int = 0
    gap_m: float | None = None
    near_m: float | None = None
    far_m: float | None = None
    xy: tuple[float, float] | None = None
    faces: int = 0
    sigma_m: float | None = None
    expires_ms: int = 0

    @property
    def indicated(self):
        return not self.reason


def witnesses(xy, horizontal):
    """Bracket distance using containing balls and points inside the hull.

    The pivot balls cover the linkage across all rocker/bogie angles in
    this simulator. A point just inside the front face provides an upper
    bound even if both front tires are well off the centerline.
    """
    query = np.asarray(xy)
    pivots = horizontal[:2, 1] * 0.366
    lower = min(
        math.hypot(*query) - 0.62,
        math.hypot(*(query - pivots)) - 0.71,
        math.hypot(*(query + pivots)) - 0.71,
    )
    # Point on the projected line obeying -0.30 <= body y <= 0.30.
    axis = horizontal[:2, 1]
    origin = horizontal[:2] @ np.array([0.349, 0.0, 0.01])
    y = np.clip((query - origin) @ axis / (axis @ axis), -0.299, 0.299)
    upper = math.hypot(*(query - (origin + axis * y)))
    return max(0.0, lower), upper


@dataclass(frozen=True)
class AtExposure:
    stamp: Stamp
    camera: Pose

    def at(self, stamp):
        if self.stamp != stamp:
            raise ValueError("pose_stamp")
        return self.camera


def check(
    request: Request,
    data: Evidence,
    optics: Horizon,
    *,
    now: int,
    held=False,
    rule="bracket",
    observer="checked",
):
    """Process one immutable stop window. No OR across repeated attempts."""
    if observer not in ("classic", "checked"):
        raise ValueError("observer")
    if rule not in ("legacy", "bracket"):
        raise ValueError("arrival rule")
    if type(held) is not bool or held:
        return Check("hold")
    try:
        return _check(request, data, optics, now, rule, observer)
    except ValueError as exc:
        return Check(str(exc) or "invalid_evidence")


def validate(req, data, optics, now):
    natural(now)
    if (
        len(data.packets) != FRAMES
        or len(data.motion) != SAMPLES
        or len(data.receipts) != FRAMES
    ):
        raise ValueError("incomplete_stop")
    first = req.stop_ms - (SAMPLES - 1) * PERIOD
    for i, s in enumerate(data.motion):
        if (
            s.run != req.run
            or s.stamp.age(now, req.epoch) >= 300
            or s.stamp.ms != first + i * PERIOD
        ):
            raise ValueError("motion_history")
        if not s.resting():
            raise ValueError("motion")
        delta = data.motion[0].pose.relative(s.pose)
        if math.hypot(delta.x, delta.y) > 0.025 or abs(delta.yaw) > 0.020:
            raise ValueError("pose_motion")
    end = data.motion[-1]
    profile = Profile.read()
    expires = end.stamp.expires(80)
    if now >= expires:
        raise ValueError("stale_motion")
    samples = {s.stamp.ms: s for s in data.motion}
    hashes = set()
    last = -1
    exposures = []
    for i, (pkt, recorded) in enumerate(zip(data.packets, data.receipts, strict=True)):
        frame = pkt.image
        if (
            pkt.run != req.run
            or frame.seq != req.latest + i + 1 - FRAMES
            or pkt.fingerprint() != recorded
        ):
            raise ValueError("association")
        if frame.stamp.ms not in samples or (
            i and not 40 <= frame.stamp.ms - data.packets[i - 1].image.stamp.ms <= 80
        ):
            raise ValueError("exposure_time")
        s = samples[frame.stamp.ms]
        if s.stamp != frame.stamp:
            raise ValueError("pose_stamp")
        natural(pkt.received)
        stamps = (frame.stamp, frame.depth_stamp, pkt.up.stamp)
        if not (
            max(t.ms + t.error_ms for t in stamps) <= pkt.received <= now
            and last <= pkt.received
        ):
            raise ValueError("receipt_time")
        last = pkt.received
        expires = min(expires, *(t.expires(profile.observation_ms) for t in stamps))
        # A copied pair under new stamps is still a single observation.
        payload = hashlib.sha256(frame.gray.tobytes())
        payload.update(frame.depth.tobytes())
        if payload.digest() in hashes:
            raise ValueError("duplicate_pixels")
        hashes.add(payload.digest())
        aligned = optics.level(frame, pkt.serial, pkt.up, now=now, epoch=req.epoch)
        odom = AtExposure(s.stamp, s.pose.compose(aligned.optical_origin))
        exposures.append((s, aligned, odom))
    if data.packets[-1].image.stamp != end.stamp:
        raise ValueError("motion_endpoint")
    if now >= expires:
        raise ValueError("expired")
    return profile, end, expires, exposures


def _check(req, data, optics, now, rule, observer):
    profile, end, expires, exposures = validate(req, data, optics, now)
    lock = PostLock(
        profile,
        # The optical center moves vertically with static suspension tilt.
        # Keep one common height for the stationary lock window.
        replace(optics.rig, height_m=exposures[-1][1].height_m),
        req.marker,
        req.epoch,
        fit_baseline_m=0.12 if observer == "checked" else None,
    )
    readings = []
    seen = 0
    for s, aligned, odom in exposures:
        sample = lock.observe(
            now, aligned.image, odom, 0.14 * max(map(abs, s.rates)), s.yaw_rate
        )
        if sample is None:
            return Check(lock.reason, seen)
        seen += 1
        if math.dist(sample.xy, req.map_xy) > 0.36:
            return Check("map_disagreement", seen)
        if req.prior is not None and math.dist(req.prior, sample.xy) > 0.095:
            return Check("survey_disagreement", seen)
        readings.append(sample)
    last = lock.target(now)
    if last is None:
        return Check(lock.reason, seen)
    expires = min(expires, lock.expires)
    if now >= expires:
        return Check("expired", seen)
    body = Footprint()
    gap = body.clearance(end.pose, last.xy)
    reason = ""
    near, far = math.inf, 0.0
    horizontal = data.packets[-1].up.horizontal()
    for target in readings:
        xy = end.pose.local(*target.xy)
        if xy[0] <= 0.0 or abs(math.atan2(xy[1], xy[0])) > 0.50:
            return Check("direction", seen)
        lo, hi = witnesses(xy, horizontal)
        margin = 3.0 * target.sigma_m + 0.006
        near = min(near, lo - margin)
        far = max(far, hi + margin)
    if rule == "legacy":
        if not in_band(last, end.pose, body):
            reason = "footprint"
    elif near < TOO_NEAR:
        reason = "near_bound"
    elif far > TOO_FAR:
        reason = "far_bound"
    return Check(
        reason, seen, gap, near, far, last.xy, last.faces, last.sigma_m, expires
    )


@dataclass(frozen=True)
class Hint:
    """A departure observation never qualifies as an arrival."""

    request: Request
    ready_ms: int
    expires_ms: int
    xy: tuple[float, float] | None
    reason: str

    def at(self, request, now):
        if self.reason or not self.ready_ms <= natural(now) < self.expires_ms:
            return None
        if self.request != request:
            return None
        return self.xy


def sight(
    request: Request, data: Evidence, optics: Horizon, *, now: int, agreement=0.36
):
    """Three independent far exposures can refine the mapped coordinate.

    Keep the far and near workspaces separate. No forecast or physics state
    is available. The next route may see only a time-checked Hint.
    """
    if not finite(agreement) or not 0.08 <= agreement <= 0.36:
        raise ValueError("agreement")
    key = (request, natural(now))
    try:
        _, _, expires, exposures = validate(request, data, optics, now)
        readings = []
        for s, aligned, odom in exposures:
            frame = aligned.image
            est = post_check.observe(
                frame.gray, frame.depth, frame.camera, request.marker, baseline=0.12
            )
            x, y, z = est.optical_m
            height = aligned.height_m - y
            if not (
                0.47 <= height <= 1.53 and 3.2 <= z <= 5.0 and est.sigma_axis_m < 0.018
            ):
                raise ValueError("survey_workspace")
            xy = odom.at(frame.stamp).point(z, -x)
            if math.dist(xy, request.map_xy) > agreement:
                raise ValueError("map_disagreement")
            if any(
                math.dist(xy, r[:2]) > 0.075 or abs(height - r[2]) > 0.07
                for r in readings
            ):
                raise ValueError("inconsistent")
            readings.append((*xy, height))
        center = tuple(map(float, np.median(readings, axis=0)[:2]))
        if math.dist(center, request.map_xy) > agreement:
            raise ValueError("map_disagreement")
        return Hint(*key, expires, center, "")
    except ValueError as exc:
        return Hint(*key, now, None, str(exc) or "invalid_survey")
