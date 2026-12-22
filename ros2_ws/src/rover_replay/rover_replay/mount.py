"""Estimate a fixed camera mount from a grouped, rectified optical survey.

Survey groups are independent stationary setups in a common reference frame.
Only the fit split goes into the pose estimate and its delete-one sensitivity.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

import cv2 as cv
import numpy as np

from perception.post_observation import Camera
from .records import digest, finite, identifier, parse


@dataclass(frozen=True, slots=True)
class Group:
    name: str
    xyz: np.ndarray
    uv: np.ndarray
    depth: np.ndarray


@dataclass(frozen=True, slots=True)
class PoseFit:
    """base_from_optical. Base axes are forward, left and up."""

    rotation: np.ndarray
    position: np.ndarray

    def matrix(self):
        result = np.eye(4)
        result[:3, :3] = self.rotation
        result[:3, 3] = self.position
        return result

    def optical(self, xyz):
        return (xyz - self.position) @ self.rotation

    def residual(self, group, camera):
        p = self.optical(group.xyz)
        if np.any(p[:, 2] <= 0.1) or not np.isfinite(p).all():
            raise ValueError("behind_camera")
        uv = p @ camera.matrix().T
        return np.linalg.norm(uv[:, :2] / uv[:, 2:] - group.uv, axis=1)

    def delta(self, other):
        # Perturb the optical basis in reference axes, about the fitted origin.
        r = other.rotation @ self.rotation.T
        s = (r - r.T) * 0.5
        v = np.array([s[2, 1], s[0, 2], s[1, 0]])
        sine = np.linalg.norm(v)
        cosine = (r.trace() - 1) * 0.5
        if cosine <= 0:
            raise ValueError("unconstrained_orientation")
        if sine > 1e-12:
            v *= math.atan2(sine, cosine) / sine
        return np.r_[other.position - self.position, v]


def matrix(rows, columns):
    if (
        type(rows) is not list
        or not 4 <= len(rows) <= 50
        or any(type(r) is not list or len(r) != columns or not finite(*r) for r in rows)
    ):
        raise ValueError("survey_table")
    data = np.asarray(rows, dtype=np.float64)
    if len(np.unique(data, axis=0)) != len(data):
        raise ValueError("duplicate_point")
    return data


def load(raw):
    info = parse(raw)
    fields = {
        "format",
        "origin",
        "serial",
        "calibration",
        "reference",
        "frame",
        "camera",
        "groups",
    }
    if (
        set(info) != fields
        or info["format"] != "rectified-mount-v1"
        or info["origin"] not in ("synthetic", "recorded")
        or info["reference"] not in ("base_link", "arm_base", "tool_mount")
        or info["frame"] != "left_optical"
    ):
        raise ValueError("mount_format")
    identifier(info["serial"])
    identifier(info["calibration"])
    if set(info["camera"]) != {"width", "height", "fx", "fy", "cx", "cy"}:
        raise ValueError("rectified_camera_required")
    camera = Camera(**info["camera"])
    entries = info["groups"]
    if type(entries) is not list or not 15 <= len(entries) <= 180:
        raise ValueError("survey_size")
    names = set()
    hashes = set()
    setups = set()
    parts = {"fit": [], "check": []}
    for row in entries:
        if (
            set(row)
            != {"sample", "source_sha256", "split", "points_m", "pixels", "axial_m"}
            or row["split"] not in parts
            or not re.fullmatch("[a-f0-9]{64}", row["source_sha256"])
            or identifier(row["sample"]) in names
            or row["source_sha256"] in hashes
        ):
            raise ValueError("duplicate_or_invalid_group")
        names.add(row["sample"])
        hashes.add(row["source_sha256"])
        xyz = matrix(row["points_m"], 3)
        uv = matrix(row["pixels"], 2)
        depths = row["axial_m"]
        if (
            len(uv) != len(xyz)
            or np.max(np.abs(xyz)) > 20
            or np.min(uv) < 0
            or np.max(uv[:, 0]) >= camera.width
            or np.max(uv[:, 1]) >= camera.height
            or type(depths) is not list
            or len(depths) != len(uv)
            or any(
                z is not None and (not finite(z) or not 0.10 < z <= 15.0)
                for z in depths
            )
        ):
            raise ValueError("survey_bounds")
        # Reordering the same panel cannot turn fit data into a check.
        setup = tuple(sorted(tuple(x) for x in np.round(xyz, 5)))
        if setup in setups:
            raise ValueError("reused_setup")
        setups.add(setup)
        parts[row["split"]].append(
            Group(row["sample"], xyz, uv, np.asarray(depths, dtype=float))
        )
    if len(parts["fit"]) < 10 or len(parts["check"]) < 5:
        raise ValueError("survey_split")
    return info, camera, parts["fit"], parts["check"]


def arrays(groups):
    return np.vstack([g.xyz for g in groups]), np.vstack([g.uv for g in groups])


def coverage(groups, camera):
    xyz, uv = arrays(groups)
    span = np.linalg.svd(xyz - xyz.mean(axis=0), compute_uv=False) / math.sqrt(len(xyz))
    if span[-1] < 0.065 or np.any(
        np.ptp(uv, axis=0) < [0.4 * camera.width, 0.3 * camera.height]
    ):
        raise ValueError("insufficient_geometry")
    return span.tolist()


def fit_pose(groups, camera, initial=None):
    xyz, uv = arrays(groups)
    k = camera.matrix()
    if initial is None:
        ok, r, t, _ = cv.solvePnPRansac(
            xyz,
            uv,
            k,
            None,
            iterationsCount=300,
            reprojectionError=2.0,
            confidence=0.999,
            flags=cv.SOLVEPNP_EPNP,
        )
        if not ok:
            raise ValueError("pose_consensus")
    else:
        r = cv.Rodrigues(initial.rotation.T)[0]
        t = (-initial.rotation.T @ initial.position).reshape(3, 1)
        r, t = cv.solvePnPRefineLM(xyz, uv, k, None, r, t)
    rot = cv.Rodrigues(r)[0].T
    pose = PoseFit(rot, -rot @ t.ravel())
    if not np.isfinite(pose.matrix()).all() or np.linalg.norm(pose.position) > 4:
        raise ValueError("mount_extent")
    return pose


def train(groups, camera):
    keep = groups
    coverage(keep, camera)
    pose = fit_pose(keep, camera)
    for _ in range(5):
        accepted = []
        for g in keep:
            error = pose.residual(g, camera)
            if np.median(error) <= 1.75 and np.max(error) <= 3.0:
                accepted.append(g)
        if len(accepted) < max(8, 0.8 * len(groups)):
            raise ValueError("insufficient_consensus")
        stable = len(accepted) == len(keep)
        keep = accepted
        pose = fit_pose(keep, camera, pose)
        if stable:
            break
    else:
        raise ValueError("unstable_consensus")
    span = coverage(keep, camera)
    predicted = pose.optical(arrays(keep)[0])[:, 2]
    if np.ptp(predicted) < 0.80 or np.min(predicted) < 0.25:
        raise ValueError("insufficient_depth_span")
    errors = []
    for i in range(len(keep)):
        subset = keep[:i] + keep[i + 1 :]
        coverage(subset, camera)
        errors.append(pose.delta(fit_pose(subset, camera, pose)))
    values = np.asarray(errors)
    delta = values - values.mean(axis=0)
    covariance = delta.T @ delta * ((len(keep) - 1) / len(keep))
    sensitivity = dict(
        covariance=covariance.tolist(),
        max_shift_m=float(np.linalg.norm(values[:, :3], axis=1).max()),
        max_angle_rad=float(np.linalg.norm(values[:, 3:], axis=1).max()),
    )
    return pose, keep, span, sensitivity


def reconstruct(camera, uv, z):
    unit = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(camera.matrix()).T
    return unit * z[:, None]


def stats(values):
    if not len(values):
        return None
    return dict(
        zip(("median", "p95", "max"), np.quantile(values, [0.50, 0.95, 1]).tolist())
    )


def evaluate(groups, camera, pose):
    rows = []
    pixels = []
    metric = []
    axial = []
    for group in groups:
        e = pose.residual(group, camera)
        ok = np.isfinite(group.depth)
        points = reconstruct(camera, group.uv[ok], group.depth[ok])
        predicted = points @ pose.rotation.T + pose.position
        err = np.linalg.norm(predicted - group.xyz[ok], axis=1)
        z_error = group.depth[ok] - pose.optical(group.xyz[ok])[:, 2]
        rows.append(
            dict(
                sample=group.name,
                pixels=e.tolist(),
                valid_depth=ok.tolist(),
                errors_m=err.tolist(),
                axial_residual_m=z_error.tolist(),
            )
        )
        pixels.extend(e)
        metric.extend(err)
        axial.extend(z_error)
    return dict(
        reprojection_px=stats(pixels),
        point_error_m=stats(metric),
        axial_bias_m=float(np.median(axial)) if axial else None,
        depth_coverage=len(metric) / len(pixels),
        groups=rows,
    )


def solve(raw):
    info, camera, fit, check = load(raw)
    try:
        pose, keep, span, sensitivity = train(fit, camera)
    except cv.error as exc:
        raise ValueError("mount_fit") from exc
    retained = {g.name for g in keep}
    flagged = [g.name for g in fit if g.name not in retained]
    checks = []
    try:
        coverage(check, camera)
        if np.ptp(pose.optical(arrays(check)[0])[:, 2]) < 0.80:
            checks.append("check_depth_span")
    except ValueError:
        checks.append("check_geometry")
    training = evaluate(keep, camera, pose)
    validation = evaluate(check, camera, pose)
    for part in (training, validation):
        if part["reprojection_px"]["p95"] > 1.5 or part["reprojection_px"]["max"] > 3.0:
            checks.append("pixel_error")
    if validation["depth_coverage"] < 0.95:
        checks.append("depth_coverage")
    d = validation["point_error_m"]
    if (
        d is None
        or d["p95"] > 0.045
        or d["max"] > 0.080
        or abs(validation["axial_bias_m"]) > 0.015
    ):
        checks.append("depth_error")
    if sensitivity["max_shift_m"] > 0.015 or sensitivity["max_angle_rad"] > 0.007:
        checks.append("sensitivity")
    return dict(
        format="mount-review-v1",
        source_sha256=digest(raw),
        **{
            k: info[k]
            for k in ("origin", "serial", "reference", "frame", "camera", "calibration")
        },
        reference_from_optical=pose.matrix().tolist(),
        fit_span_m=span,
        excluded=flagged,
        sensitivity=sensitivity,
        fit=training,
        check=validation,
        holds=sorted(set(checks)),
        reviewable=not checks,
        hardware_authorized=False,
    )
