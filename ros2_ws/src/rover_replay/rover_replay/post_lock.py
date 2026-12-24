"""Capture-time projection and an expiring local lock on a stationary prism."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from perception.post_observation import Rejected
from perception.post_prism import observe_prism

from .camera import RGBD, Rig
from .clock import Stamp
from .geometry import Footprint, Pose
from .localization import Localizer
from .navigation import Proposal, clamp
from .records import Profile, finite, natural


@dataclass(frozen=True, slots=True)
class LocalPost:
    stamp: Stamp
    seq: int
    xy: tuple[float, float]
    sigma_m: float
    faces: int
    height_m: float
    depth_residual_m: float


def project(
    point,
    exposure: Pose,
    rig: Rig,
    covariance: np.ndarray,
    clock_error_s: float,
    speed: float,
    yaw_rate: float,
):
    """Project a level optical observation and propagate joint uncertainty.

    Input covariance order is optical x, optical z, relative odometry plus
    mount x/y/yaw in the local frame. Timing error is a separate bound.
    """
    if (
        len(point) != 3
        or not finite(*point, clock_error_s, speed, yaw_rate)
        or not 0 <= clock_error_s <= 0.002
    ):
        raise ValueError("invalid_projection")
    cov = np.asarray(covariance, dtype=float)
    if (
        cov.shape != (5, 5)
        or not np.isfinite(cov).all()
        or not np.allclose(cov, cov.T, atol=1e-12, rtol=0.0)
        or np.min(np.linalg.eigvalsh(cov)) <= 0
    ):
        raise ValueError("unknown_covariance")
    x, _, z = point
    camera = exposure.compose(rig.mount)
    c, s = math.cos(camera.yaw), math.sin(camera.yaw)
    dx, dy = z * c + x * s, z * s - x * c
    j = np.array([[s, c, 1.0, 0.0, -dy], [-c, s, 0.0, 1.0, dx]])
    output = j @ cov @ j.T
    dt = clock_error_s * (
        abs(speed)
        + abs(yaw_rate) * (math.hypot(x, z) + math.hypot(rig.mount.x, rig.mount.y))
    )
    return (camera.x + dx, camera.y + dy), math.sqrt(
        float(np.linalg.eigvalsh(output)[-1])
    ) + dt


class PostLock:
    """Invalidate on negative evidence, role change, skew or loss of continuity."""

    def __init__(
        self,
        profile: Profile,
        rig: Rig,
        marker_id: int,
        epoch: int,
        *,
        fit_baseline_m: float | None = None,
    ):
        # Opt in only for the calibrated, rectified stereo fixture. Keep
        # the earlier observer and the close-range workspace by default.
        if fit_baseline_m is not None and (
            not finite(fit_baseline_m) or not 0.04 <= fit_baseline_m <= 0.35
        ):
            raise ValueError("stereo_baseline")
        self._baseline = fit_baseline_m
        self.profile = profile
        self.rig = rig
        self.marker_id = natural(marker_id, 0, 49)
        self.epoch = natural(epoch, 1)
        self._samples = deque(maxlen=3)
        self._last_seq = 0
        self._last_stamp = -1
        self.reason = "unseen"

    def clear(self, reason):
        self.reason = reason
        self._samples.clear()

    def observe(
        self, now: int, image: RGBD, odom: Localizer, speed: float, yaw_rate: float
    ) -> LocalPost | None:
        try:
            natural(image.seq, 1)
            if image.seq <= self._last_seq or image.stamp.ms <= self._last_stamp:
                raise ValueError("order")
            if self._last_seq and (
                image.seq != self._last_seq + 1
                or image.stamp.ms - self._last_stamp > 100
            ):
                self.clear("gap")
            self._last_seq = image.seq
            self._last_stamp = image.stamp.ms
            if (
                image.camera != self.rig.camera
                or image.calibration != self.rig.calibration
            ):
                raise ValueError("calibration")
            a, b = image.stamp, image.depth_stamp
            if (
                abs(a.ms - b.ms) > 10
                or a.error_ms + b.error_ms > self.profile.sync_error_ms
            ):
                raise ValueError("pair")
            total = a.error_ms + b.error_ms
            if (
                max(a.age(now, self.epoch), b.age(now, self.epoch))
                >= self.profile.observation_ms
            ):
                raise ValueError("expired")
            stamp = Stamp(self.epoch, min(a.ms, b.ms), total)
            if stamp.age(now, self.epoch) >= self.profile.observation_ms:
                raise ValueError("expired")
            exposure = odom.at(a)
            inputs = image.gray, image.depth, image.camera, self.marker_id, 0.15, 0.20
            if self._baseline is None:
                est = observe_prism(*inputs)
            else:
                from perception.post_check import observe

                est = observe(*inputs, baseline=self._baseline)
            height = self.rig.height_m - est.optical_m[1]
            if not (0.5 <= height <= 1.5 and 0.8 <= est.optical_m[2] <= 3.4):
                raise ValueError("workspace")
            # Floors belong to this virtual rig. Preserve calibration error
            # even for a very small planar residual.
            sigma_z = 0.011 + est.max_plane_rms_m
            cov = np.diag(np.square([0.01, sigma_z, 0.012, 0.012, 0.006]))
            xy, sigma = project(
                est.optical_m, exposure, self.rig, cov, total * 0.001, speed, yaw_rate
            )
            if sigma > 0.045:
                raise ValueError("uncertainty")
            if any(
                math.dist(xy, p.xy) > 0.07 or abs(height - p.height_m) > 0.07
                for p in self._samples
            ):
                raise ValueError("inconsistent")
            sample = LocalPost(
                stamp, image.seq, xy, sigma, est.faces, height, est.max_depth_residual_m
            )
            self._samples.append(sample)
            self.reason = "locked" if len(self._samples) == 3 else "acquiring"
            return sample
        except (Rejected, ValueError) as exc:
            self.clear(str(exc))
            return None

    @property
    def expires(self) -> int:
        return (
            self._samples[0].stamp.expires(self.profile.observation_ms)
            if len(self._samples) == 3
            else 0
        )

    def target(self, now: int) -> LocalPost | None:
        if len(self._samples) < 3:
            return None
        try:
            self._samples[-1].stamp.age(now, self.epoch)
            if (
                self._samples[0].stamp.age(now, self.epoch)
                >= self.profile.observation_ms
            ):
                self.clear("expired")
                return None
        except ValueError:
            self.clear("clock")
            return None
        return self._samples[-1]


def approach(target: LocalPost, local: Pose, body: Footprint) -> tuple[Proposal, float]:
    forward, left = local.local(*target.xy)
    gap = body.clearance(local, target.xy)
    if (
        not finite(gap, target.sigma_m)
        or target.sigma_m <= 0
        or gap - 3 * target.sigma_m < 0.4
        or forward <= 0
    ):
        raise ValueError("terminal_margin")
    error = math.atan2(left, forward)
    if abs(error) > 0.42:
        raise ValueError("off_axis")
    if gap <= 0.74 and abs(error) <= 0.045:
        return Proposal(0.0, 0.0, "settle"), gap
    v = 0.0 if abs(error) > 0.16 else min(0.35, max(0.0, 0.95 * (gap - 0.69)))
    return Proposal(v, clamp(error * 1.75, 0.4), "approach"), gap


def in_band(target: LocalPost, local: Pose, body: Footprint) -> bool:
    gap = body.clearance(local, target.xy)
    return (
        0.0 < target.sigma_m <= 0.045
        and 0.4 <= gap - 3 * target.sigma_m
        and gap + 3 * target.sigma_m <= 1.0
    )
