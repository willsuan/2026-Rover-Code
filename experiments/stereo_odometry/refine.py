"""Two-time stereo adjustment, with each inverse depth eliminated analytically."""

from __future__ import annotations
import cv2 as cv
import numpy as np

from .motion import Lost, apply, bearings, points, project, transform


def jacobian(cam, rays, rho, pose):
    """Predict (u, v, disparity) at t+1, left perturbation xyz then rotation."""
    t = pose[:3, 3]
    q = rays @ pose[:3, :3].T + rho[:, None] * t
    z = q[:, 2]
    if np.min(z) <= 0.05 or not np.isfinite(z).all():
        raise Lost("behind_camera")
    scale = cam.f_px / z
    u = q[:, 0] * scale
    v = q[:, 1] * scale
    d = cam.baseline_m * rho * scale
    predicted = np.column_stack((u + cam.cx_px, v + cam.cy_px, d - cam.offset_px))
    diff = np.zeros((len(z), 3, 3))
    diff[:, 0, 0] = diff[:, 1, 1] = scale
    diff[:, :, 2] = -np.column_stack((u, v, d)) / z[:, None]
    jac = np.concatenate(
        (diff * rho[:, None, None], np.cross(q[:, None, :], diff)), axis=2
    )
    ray = diff @ t
    ray[:, 2] += cam.baseline_m * scale
    return predicted, jac, ray


def refine(cam, tracks, start):
    """Use only image measurements. No displacements or gravity references."""
    first = apply(start, points(cam, tracks))
    with np.errstate(invalid="ignore", divide="ignore"):
        initial_error = np.linalg.norm(project(cam, first) - tracks.next_left, axis=1)
    subset = tracks.subset((first[:, 2] > 0.25) & (initial_error <= 3.5))
    if len(subset) < 12:
        raise Lost("adjustment_support")
    xy = bearings(cam, subset.left)
    fb = cam.f_px * cam.baseline_m
    rho0 = (subset.disparity + cam.offset_px) / fb
    rho = rho0.copy()
    measurements = np.column_stack((subset.next_left, subset.next_disparity))
    stereo = np.isfinite(subset.next_disparity)
    current = start.copy()
    # Pixel and disparity scales are hypotheses for this offline experiment.
    precision = 0.45**-2
    anchor = 0.32**-2
    for robust in (2.0, 1.0, 0.65, 0.55, 0.55, 0.55, 0.55, 0.55):
        prediction, jac, jd = jacobian(cam, xy, rho, current)
        e = measurements - prediction
        e[~stereo, 2] = 0.0
        # Robust weights for optical flow and horizontal matching residuals.
        wxy = precision / (1.0 + np.sum(e[:, :2] ** 2, axis=1) / robust**2)
        wd = anchor * stereo / (1.0 + (e[:, 2] / max(0.4, 0.68 * robust)) ** 2)
        weight = np.column_stack((wxy, wxy, wd))
        cross = np.einsum("ij,ijk->ik", weight * jd, jac)
        diag = (weight * jd * jd).sum(axis=1) + anchor * fb * fb
        bd = (weight * jd * e).sum(axis=1) + anchor * fb * fb * (rho0 - rho)
        dense = jac.reshape(-1, 6)
        # Schur complement of one independent parameter per feature.
        h = dense.T @ (weight[:, :, None] * jac).reshape(-1, 6) - cross.T @ (
            cross / diag[:, None]
        )
        rhs = dense.T @ (weight * e).reshape(-1) - cross.T @ (bd / diag)
        if not np.isfinite(h).all() or np.linalg.cond(h) > 1e10:
            raise Lost("ill_conditioned")
        step = np.linalg.solve(h + np.eye(6) * 1e-7, rhs)
        if not np.isfinite(step).all() or np.linalg.norm(step) > 0.5:
            raise Lost("unstable_increment")
        rho += (bd - cross @ step) / diag
        if np.any(rho <= 0):
            raise Lost("depth_sign")
        current = transform(cv.Rodrigues(step[3:])[0], step[:3]) @ current
        if robust <= 0.55 and np.linalg.norm(step) < 1e-7:
            break
    return current
