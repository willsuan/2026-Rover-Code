"""Estimate short camera motion from pairs of real images or virtual exposures."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from stereo_odometry import motion as M, sparse as Q
from stereo_quality.data import Images, Stereo
from .imu import Interval


@dataclass(frozen=True)
class Mount:
    calibration: Stereo
    body_from_optical: np.ndarray
    usable_rows: int

    def __post_init__(self):
        m = self.body_from_optical
        if (
            not isinstance(self.calibration, Stereo)
            or m.shape != (4, 4)
            or not np.isfinite(m).all()
            or not np.array_equal(m[3], [0, 0, 0, 1])
            or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), rtol=0, atol=1.0e-7)
            or np.linalg.det(m[:3, :3]) < 0.9999
            or np.linalg.norm(m[:3, 3]) > 2.0
            or type(self.usable_rows) is not int
            or not 48 <= self.usable_rows <= self.calibration.height
        ):
            raise ValueError("unknown camera mount")

    def body(self, cam_motion):
        a = self.body_from_optical
        return a @ M.invert(cam_motion) @ M.invert(a)

    def rotation(self, imu):
        r = self.body_from_optical[:3, :3]
        return r.T @ imu.previous_from_current.T @ r


@dataclass(frozen=True)
class Pair:
    image: Images
    stereo: np.ndarray


def disparity(model, image):
    return model.compute(image.left, image.right).astype(np.float32) / 16.0


class Matcher:
    """One bounded disparity map per image. Carry it to the next interval."""

    def __init__(self, mount: Mount):
        self.mount = mount
        cam = mount.calibration
        self.stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=((cam.span + 15) // 16) * 16,
            blockSize=5,
            P1=8 * 25,
            P2=32 * 25,
            disp12MaxDiff=1,
            uniquenessRatio=7,
            preFilterCap=31,
            mode=cv2.STEREO_SGBM_MODE_SGBM,
        )

    def prepare(self, image):
        if type(image) is not Images or image.camera != self.mount.calibration:
            raise ValueError("camera identity changed")
        # Sensor APIs commonly recycle their backing buffer at the next read.
        photo = Images(image.camera, image.left.copy(), image.right.copy())
        return Pair(photo, disparity(self.stereo, photo))

    def tracks(self, prior, current):
        h = self.mount.usable_rows
        p = cv2.goodFeaturesToTrack(
            prior.image.left[:h],
            maxCorners=160,
            qualityLevel=0.013,
            minDistance=6,
            blockSize=5,
        )
        if p is None:
            raise M.Lost("empty")
        x, y, fb = Q.track(prior.image.left, current.image.left, p.reshape(-1, 2))
        if not len(x):
            raise M.Lost("disconnected")
        d0 = read(prior.stereo, x)
        d1 = read(current.stereo, y)
        ok = (y[:, 1] < h) & np.isfinite(d0) & (fb < 0.85)
        if not ok.any():
            raise M.Lost("no_depth")
        return Q.Tracks(
            x[ok].astype(float),
            y[ok].astype(float),
            d0[ok],
            d1[ok],
            fb[ok].astype(float),
        )


def read(d, p):
    """Bilinear stereo sampling with a separate validity footprint."""
    coords = p.astype("f4")[:, None, :]
    a = cv2.remap(d, coords, None, cv2.INTER_LINEAR, borderValue=-1.0).ravel()
    ok = cv2.remap(
        (d >= 1.5).astype("f4"), coords, None, cv2.INTER_LINEAR, borderValue=0.0
    ).ravel()
    return np.where((ok >= 0.999) & (a >= 1.5), a, np.nan).astype(float)


def translation(cam, tracks, rotation):
    """Solve metric translation at a measured rotation by robust reprojection.

    If X is an earlier point rotated into the new camera, then
    t_x - u t_z = u X_z - X_x for normalized next bearing (u,v,1).
    Two equations per point give a linear seed, reweighted in pixel units.
    """
    if len(tracks) < 12:
        raise M.Lost("few_tracks")
    world = M.points(cam, tracks) @ rotation.T
    b = M.bearings(cam, tracks.next_left)[:, :2]
    z = world[:, 2]
    if np.count_nonzero(z > 0.25) < 12:
        raise M.Lost("behind_camera")
    design = np.zeros((len(world), 2, 3))
    design[:, 0, 0] = 1.0
    design[:, 1, 1] = 1.0
    design[:, :, 2] = -b
    rhs = b * z[:, None] - world[:, :2]
    h = design.reshape(-1, 3)
    target = rhs.ravel()
    t = np.zeros(3)
    for cutoff in (3.0, 1.0, 0.45, 0.30, 0.24):
        depth = z + t[2]
        scale = cam.f_px / np.maximum(depth, 0.25)
        residual = (h @ t - target).reshape(-1, 2) * scale[:, None]
        distance = np.sum(residual**2, axis=1)
        weight = (
            scale**2
            * (depth > 0.25)
            / ((1 + distance / cutoff**2) * (1 + (tracks.fb / 0.55) ** 2))
        )
        # Suppress surfaces whose measured inverse depth disagrees.
        if cutoff <= 1.0:
            delta = scale * cam.baseline_m - cam.offset_px - tracks.next_disparity
            weight *= np.where(
                np.isfinite(delta), 1.0 / (1.0 + (delta / 0.8) ** 2), 0.6
            )
        jac = h.T * np.repeat(weight, 2)
        system = jac @ h
        if np.linalg.cond(system) > 1.0e6:
            raise M.Lost("translation_geometry")
        t = np.linalg.solve(system, jac @ target)
    return M.transform(rotation, t)


@dataclass(frozen=True)
class Step:
    velocity: np.ndarray
    translation: np.ndarray
    camera_motion: np.ndarray
    observations: int
    inliers: int
    paired: int
    bins: int
    median: float
    high: float
    angle_error: float


def evaluate(mount, tracks, imu: Interval, method):
    cam = mount.calibration
    if method == "pnp":
        pose = M.solve(cam, tracks)
    elif method == "stereo":
        pose = M.solve(cam, tracks, method)
    elif method == "gyro":
        transform = translation(cam, tracks, mount.rotation(imu))
        pose = M.screen(cam, tracks, transform, "gyro")
    else:
        raise ValueError("unknown optical solver")
    return convert(mount, pose, imu)


def convert(mount, pose, imu):
    relative = mount.body(pose.current_from_previous)
    t = relative[:3, 3]
    r = relative[:3, :3] @ imu.previous_from_current.T
    angle = float(np.arccos(np.clip((np.trace(r) - 1) * 0.5, -1.0, 1.0)))
    return Step(
        imu.velocity(t),
        t,
        pose.current_from_previous,
        pose.candidates,
        pose.inliers,
        pose.stereo_inliers,
        pose.cells,
        pose.median_px,
        pose.p95_px,
        angle,
    )
