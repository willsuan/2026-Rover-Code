"""Synthetic-only marker images and evaluator-controlled registration errors."""

from __future__ import annotations

from math import cos, radians, sin
from functools import lru_cache

import cv2 as cv
import numpy as np

from grip_depth import head_data, scene
from rover_replay.records import canonical, digest
from . import measure as M

CONDITIONS = (
    "nominal",
    "common",
    "missing",
    "one_eye",
    "three_outliers",
    "tilt",
    "dim",
    "coarse",
    "moved_plate",
    "moved_all",
)
SUPERSAMPLE = 3
MARKER_PIXELS = 120


def surveyed():
    result = []
    for i, look in enumerate(head_data.LOOKS):
        rig = scene.calibration(1, "clear", look=look)
        result.append(
            dict(
                sensor_id=f"fixture-{i}",
                calibration_id=f"static-{i}",
                focal_px=scene.F,
                principal_px=[scene.CX, scene.CX],
                rotation=rig.rotation.tolist(),
                translation_m=rig.translation.tolist(),
            )
        )
    return result


def change(seed):
    rng = np.random.default_rng([781633, seed])
    length = rng.uniform(6, 14)
    heading = rng.uniform(-np.pi, np.pi)
    return M.Change(
        (length * cos(heading), length * sin(heading)), radians(rng.uniform(-2, 2))
    )


def reframe(camera, rotation, translation_mm):
    """Set table coordinates to R x + t. The optical frame stays fixed."""
    old = np.array(camera["rotation"])
    r = old @ rotation.T
    t = np.array(camera["translation_m"]) - r @ translation_mm / 1000
    revised = dict(camera, rotation=r.tolist(), translation_m=t.tolist())
    return dict(revised, calibration_id="test-" + digest(canonical(revised))[:24])


def shift(camera, delta):
    if delta == M.Change():
        return camera
    rotation = np.eye(3)
    rotation[:2, :2] = delta.rotation()
    return reframe(camera, rotation, np.array([*delta.xy_mm, 0.0]))


def reported(actual, seed, key):
    if key not in CONDITIONS:
        raise ValueError("unknown registration condition")
    if key in ("nominal", "moved_plate", "moved_all"):
        return actual
    if key == "tilt":
        a = radians(0.75)
        rotate = np.array([[1, 0, 0], [0, cos(a), -sin(a)], [0, sin(a), cos(a)]])
        return [reframe(v, rotate, np.zeros(3)) for v in actual]
    return [
        v if key == "one_eye" and i else shift(v, change(seed))
        for i, v in enumerate(actual)
    ]


def replace_spec(spec, cameras):
    if spec["source"] != "synthetic":
        raise ValueError("simulation-only calibration experiment")
    rows = [
        [dict(entry, calibration_id=c["calibration_id"]) for entry in row]
        for c, row in zip(cameras, spec["frames"], strict=True)
    ]
    return dict(spec, cameras=cameras, frames=rows)


def location(seed, condition):
    """Marker pose scatter is shared by both cameras in the same trial."""
    if condition not in CONDITIONS:
        raise ValueError("unknown registration condition")
    rng = np.random.default_rng([seed, 990481])
    misprints = set(
        rng.choice(
            M.PLATE,
            size=3 if condition == "three_outliers" else int(seed % 4 == 0),
            replace=False,
        )
    )
    result = {}
    for code, center in M.SURVEY.items():
        jitter = rng.normal(0.0, 0.12, 2)
        angle = rng.normal(0.0, 0.003)
        offset = rng.normal(0.0, 0.09)
        bad_axis = rng.uniform(-np.pi, np.pi)
        if condition == "missing" and code == M.WITNESS[0]:
            continue
        if code in misprints:
            jitter += 5 * np.array([cos(bad_axis), sin(bad_axis)])
        xy = M.SIDE_MM / 2 * np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])
        xy = M.Change(yaw_rad=angle).apply(xy) + center + jitter
        if condition == "moved_all" or (condition == "moved_plate" and code in M.PLATE):
            xy = change(seed).apply(xy)
        result[code] = np.column_stack((xy, np.full(4, offset)))
    return result


@lru_cache(maxsize=len(M.SURVEY))
def marker(code):
    dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    result = cv.aruco.generateImageMarker(dictionary, code, MARKER_PIXELS)
    result.flags.writeable = False
    return result


def project(camera, xyz_mm):
    optical = (xyz_mm / 1000) @ np.asarray(camera["rotation"]).T + camera[
        "translation_m"
    ]
    if optical[:, 2].min() <= 0:
        raise ValueError("behind the camera")
    return (M.SIZE - 1) / 2 + 4 * camera["focal_px"] * optical[:, :2] / optical[:, 2:]


def paint(image, code, points):
    # The outer boundaries of the 6x6 cells are half a pixel outside the
    # first/last pixel centers. Supersample each small patch before blur.
    start = np.maximum(np.floor(points.min(0)).astype(int) - 2, 0)
    end = np.minimum(np.ceil(points.max(0)).astype(int) + 3, M.SIZE)
    if np.any(end <= start):
        return
    size = tuple(map(int, end - start))
    patch = tuple(int(side * SUPERSAMPLE) for side in size)
    source = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]) * MARKER_PIXELS - 0.5
    dest = np.float32((points - start + 0.5) * SUPERSAMPLE - 0.5)
    matrix = cv.getPerspectiveTransform(source, dest)
    projected = cv.warpPerspective(
        marker(code), matrix, patch, flags=cv.INTER_LINEAR, borderValue=255
    )
    image[start[1] : end[1], start[0] : end[0]] = cv.resize(
        projected, size, interpolation=cv.INTER_AREA
    )


def render(camera, seed, marks, index, key):
    image = np.full((M.SIZE, M.SIZE), 255, np.uint8)
    for k, xyz in marks.items():
        paint(image, k, project(camera, xyz))
    rng = np.random.default_rng([seed, 32526, index])
    sigma = rng.uniform(0.45, 1.00)
    blurred = cv.GaussianBlur(image, (7, 7), sigma)
    white = rng.uniform(185, 245)
    dark = rng.uniform(10, 45)
    if key == "dim":
        white = rng.uniform(40, 95)
        dark *= 0.4
    # Smooth illumination gradient, then independent read noise.
    gain = np.linspace(1, rng.uniform(0.75, 1.1), M.SIZE, dtype=np.float32)
    gray = dark + (white - dark) / 255 * gain * blurred
    noise = rng.standard_normal(image.shape, dtype=np.float32) * rng.uniform(2.5, 7.5)
    measured = np.clip(gray + noise, 0, 255).astype(np.uint8)
    if key == "coarse":
        small = cv.resize(measured, (160, 160), interpolation=cv.INTER_AREA)
        return cv.resize(small, (M.SIZE, M.SIZE), interpolation=cv.INTER_LINEAR)
    return measured


def pair(seed, key, actual):
    marks = location(seed, key)
    return tuple(render(c, seed, marks, i, key) for i, c in enumerate(actual))


def localization_mm(seed, key, correction):
    if key not in ("one_eye", "tilt"):
        raw = (
            M.Change()
            if key in ("nominal", "moved_plate", "moved_all")
            else change(seed)
        )
        return correction.compose(raw).distance()
    if key == "one_eye":
        return max(correction.compose(change(seed)).distance(), correction.distance())
    # Out-of-plane error lies outside the estimator's model. Sample both
    # signs of the rim and heights 0, 32 and 80 mm, plus the central axis.
    angles = np.arange(72) * (2 * np.pi / 72)
    xy = np.vstack(
        (np.column_stack((np.cos(angles), np.sin(angles))) * M.DISK_MM, [0, 0])
    )
    xyz = np.concatenate(
        [np.column_stack((xy, np.full(len(xy), z))) for z in (0, 32, 80)]
    )
    a = radians(0.75)
    r = np.array([[1, 0, 0], [0, cos(a), -sin(a)], [0, sin(a), cos(a)]])
    transformed = xyz @ r.T
    transformed[:, :2] = correction.apply(transformed[:, :2])
    return float(np.linalg.norm(transformed - xyz, axis=1).max())
