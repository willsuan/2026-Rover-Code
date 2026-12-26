"""Evaluator-only perturbations, simulated encoders and occluded marker frames."""

from __future__ import annotations
from dataclasses import dataclass
from math import cos, sin
import cv2 as cv
import numpy as np

from optical_release import instrument as I, trial as O
from rover_replay.records import canonical, digest
from table_witness import fixture as F, measure as M
from . import bridge as B, rays as scalar

CASES = (
    "nominal",
    "both",
    "common",
    "one",
    "tilt",
    "plate",
    "shared",
    "missing",
    "encoder",
    "coupled",
)
BIAS_RAD = 0.015
SIGMA_RAD = 0.0007


@dataclass(frozen=True)
class Layer:
    tabletop: np.ndarray
    solids: np.ndarray


def layer(sim, snapshot, camera):
    """Intersect all rays of the calibrated auxiliary image with the actual scene."""
    _, _, f, rig = O.pair_review.geometry(camera)
    origin = I.ORIGIN - rig.rotation.T @ rig.translation
    size = M.SIZE
    u = (np.arange(size) - (size - 1) / 2) / (4 * f)
    surface = np.empty((size, size), bool)
    gray = np.empty((size, size), np.uint8)
    for first in range(0, size, 32):
        rows = slice(first, first + 32)
        v = u[rows]
        x, y = np.meshgrid(u, v)
        rays = np.stack((x, y, np.ones_like(x)), axis=2).reshape(-1, 3) @ rig.rotation
        norms = np.linalg.norm(rays, axis=1)
        distance, labels = scalar.cast(
            sim.model, snapshot, origin, rays / norms[:, None]
        )
        surface[rows] = (labels == sim.table).reshape(len(v), size)
        # All occluders share the same neutral depth shading. Only this renderer
        # sees contact model IDs. Gaps in scene coverage remain dark.
        depth = distance / norms
        shade = np.where(depth > 0, np.clip(240 - 240 * depth, 48, 194), 32)
        gray[rows] = shade.reshape(len(v), size).astype(np.uint8)
    return Layer(surface, gray)


def corners(seed, key):
    kind = {"plate": "moved_plate", "shared": "moved_all", "missing": "missing"}.get(
        key, "nominal"
    )
    marks = F.location(seed, kind)
    if key == "coupled":
        a = -BIAS_RAD
        rot = np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1.0]])
        marks = {
            k: (xyz + B.ORIGIN_MM) @ rot.T - B.ORIGIN_MM for k, xyz in marks.items()
        }
    return marks


def render(camera, seed, marks, index, occlusion):
    image = np.full((M.SIZE, M.SIZE), 255, np.uint8)
    for code, xyz in marks.items():
        F.paint(image, code, F.project(camera, xyz))
    dark = image < 128
    hidden = int((dark & ~occlusion.tabletop).sum())
    pixels = int(dark.sum())
    image[~occlusion.tabletop] = occlusion.solids[~occlusion.tabletop]
    # Match the prior auxiliary camera's noise and point spread after masking.
    rng = np.random.default_rng([seed, 32526, index])
    blurred = cv.GaussianBlur(image, (7, 7), rng.uniform(0.45, 1.00))
    white = rng.uniform(185, 245)
    black = rng.uniform(10, 45)
    gain = np.linspace(1, rng.uniform(0.75, 1.1), M.SIZE, dtype=np.float32)
    gray = black + (white - black) / 255 * gain * blurred
    noise = rng.standard_normal(image.shape, dtype=np.float32) * rng.uniform(2.5, 7.5)
    return np.clip(gray + noise, 0, 255).astype(np.uint8), dict(
        hidden=hidden, ink=pixels
    )


def encoders(sim, snapshot, seed):
    rng = np.random.default_rng([seed, 653281])
    return snapshot.qpos[:5] - sim.offset + rng.normal(0, SIGMA_RAD, 5)


def reported(cameras, depth, seed, key):
    if key in ("both", "one"):
        reported, _ = O.altered(
            cameras, depth, seed, "both_shift" if key == "both" else "one_shift"
        )
    elif key in ("common", "tilt"):
        reported = F.reported(cameras, seed, key)
    else:
        reported = cameras
    # Do not expose condition names or raw simulator calibration identifiers.
    return [
        dict(
            c,
            calibration_id="lens-"
            + digest(canonical([c["sensor_id"], c["rotation"], c["translation_m"]]))[
                :24
            ],
        )
        for c in reported
    ]


def windows(sim, snapshot, cameras, depth, seed, keys=CASES):
    layers = [layer(sim, snapshot, camera) for camera in cameras]
    readings = encoders(sim, snapshot, seed)
    memo = {}
    for name in keys:
        if name not in CASES:
            raise ValueError("unknown measurement condition")
        kind = name if name in ("plate", "shared", "missing", "coupled") else "nominal"
        if kind not in memo:
            marks = corners(seed, kind)
            memo[kind] = [
                render(c, seed, marks, i, occlusion)
                for i, (c, occlusion) in enumerate(zip(cameras, layers, strict=True))
            ]
        images, occlusion = zip(*memo[kind], strict=True)
        eyes = reported(cameras, depth, seed, name)
        q = readings.copy()
        if name in ("encoder", "coupled"):
            q[0] += BIAS_RAD
        yield name, eyes, list(images), q.tolist(), list(occlusion)


def residual_mm(seed, key, correction):
    """Scoring path only. The simulated printed positions do not move the table."""
    if key in ("both", "one"):
        a = np.random.default_rng([seed, 85492]).uniform(-np.pi, np.pi)
        shift = M.Change((8 * cos(a), 8 * sin(a)))
        corrected = correction.compose(shift).distance()
        return max(corrected, correction.distance()) if key == "one" else corrected
    return F.localization_mm(
        seed, key if key in ("common", "tilt") else "nominal", correction
    )
