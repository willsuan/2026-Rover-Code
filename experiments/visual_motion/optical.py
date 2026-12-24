"""Convert two images and a measured interval of rotation into a small feature row."""

from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np

from stereo_odometry import motion as M
from . import geometry as G, photometric as P

SOLVERS = ("pnp", "stereo", "gyro", "direct")
WIDTH = 14
# valid, horizontal vx/vy, up, candidates, inliers, paired, bins, median,
# high residual, angle discrepancy, gain, intensity error, absolute disparity residual
QUALITY = 8


@dataclass(frozen=True)
class Frame:
    index: int
    pair: G.Pair | None


@dataclass(frozen=True)
class Report:
    solutions: np.ndarray
    quality: np.ndarray
    refusals: tuple[str, ...]


def confidence(mount, rows, step):
    z = M.points(mount.calibration, rows)
    est = M.apply(step.camera_motion, z)
    mask = (est[:, 2] > 0.25) & np.isfinite(rows.next_disparity)
    if not mask.any():
        return 0.0
    cam = mount.calibration
    return float(
        np.median(
            abs(
                cam.f_px * cam.baseline_m / est[mask, 2]
                - cam.offset_px
                - rows.next_disparity[mask]
            )
        )
    )


def collect(mount, tracks, step, gain=1.0, residual=0.0):
    x, y = step.velocity
    if (
        abs(x) > 1.55
        or abs(y) > 1.1
        or abs(step.translation[2]) > 0.15
        or step.angle_error > 0.12
    ):
        raise M.Lost("motion_bounds")
    a = np.array(
        [
            1.0,
            x,
            y,
            step.translation[2],
            step.observations,
            step.inliers,
            step.paired,
            step.bins,
            step.median,
            step.high,
            step.angle_error,
            gain,
            residual,
            confidence(mount, tracks, step),
        ],
        dtype="f4",
    )
    if a.shape != (WIDTH,) or not np.isfinite(a).all():
        raise ValueError("invalid image features")
    return a


class Observer:
    def __init__(self, mount):
        self.matcher = G.Matcher(mount)
        self.mount = mount
        self._frame = None

    def _take(self, index, image):
        if type(index) is not int or index != (
            0 if self._frame is None else self._frame.index + 1
        ):
            raise ValueError("images out of order")
        return Frame(index, None if image is None else self.matcher.prepare(image))

    def start(self, image):
        self._frame = self._take(0, image)

    def observe(self, index, image, imu):
        if self._frame is None or not isinstance(imu, G.Interval):
            raise ValueError("missing observation boundary")
        before = self._frame.pair
        self._frame = self._take(index, image)
        after = self._frame.pair
        result = np.zeros((len(SOLVERS), WIDTH), "f4")
        quality = np.zeros(QUALITY, "f4")

        def missing(reason):
            return Report(result, quality, (reason,) * len(SOLVERS))

        if before is None or after is None:
            return missing("missing_exposure")
        rows = self.mount.usable_rows
        for j, frame in enumerate([before, after]):
            gray = frame.image.left[:rows]
            quality[j * 3 : j * 3 + 3] = (
                gray.mean(),
                gray.std(),
                (frame.stereo[:rows] > 1.5).mean(),
            )
        try:
            t = self.matcher.tracks(before, after)
        except M.Lost as error:
            return missing(str(error))
        quality[6:] = len(t), np.median(t.fb)
        reasons = []
        gyro = None
        for i, name in enumerate(SOLVERS):
            try:
                if name == "direct":
                    if gyro is None:
                        raise M.Lost("no_initial_transform")
                    v, gain, error = P.refine(self.mount, t, imu, before, after, gyro)
                else:
                    v = G.evaluate(self.mount, t, imu, name)
                    gain, error = 1.0, 0.0
                result[i] = collect(self.mount, t, v, gain, error)
                if name == "gyro":
                    gyro = v
            except (M.Lost, cv2.error, np.linalg.LinAlgError) as error:
                reasons.append(
                    str(error) if isinstance(error, M.Lost) else type(error).__name__
                )
            else:
                reasons.append("")
        return Report(result, quality, tuple(reasons))
