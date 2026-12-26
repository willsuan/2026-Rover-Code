"""Render only additional outer rays. Physical state is confined to evaluation."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import xml.etree.ElementTree as ET

import cv2 as cv
import mujoco as mj
import numpy as np

from optical_release import instrument as I
from release_reference import rays
from release_render.check import nearest_box, TOLERANCE
from rover_replay.manip.gripper import fixture_xml
from servo_witness import fixture as F
from static_witness import source as G
from table_witness import fixture as bench
from table_witness.measure import Change
from . import support as P

STREAMS = (
    "fixed",
    "moved",
    "moving_moved",
    "moving_common",
    "skirt_moved",
    "skirt_common",
)
SHIFTS = ("u", "v")
CALIBRATION_SEED = 1298141000


def empty():
    """Model containing just the same support, no tool, obstacles or arm."""
    doc = fixture_xml(tuple(I.ORIGIN), 0.0, 0.18, 0.024, 0.8, 0.002, tool=True)
    geom = ET.fromstring(doc).find("worldbody/geom[@name='table']")
    root = ET.Element("mujoco")
    ET.SubElement(root, "worldbody").append(geom)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    snapshot = mj.MjData(model)
    mj.mj_forward(model, snapshot)
    return model, snapshot


def shifted_table(sim, window, yaw):
    """Change the sensing copies of the support outline only."""
    rot = np.eye(3)
    rot[:2, :2] = Change(yaw_rad=yaw).rotation()
    gid = sim.model.geom("table").id
    replacement = []
    for ms, original in window:
        snapshot = copy(original)
        snapshot.geom_xpos[gid] = rot @ original.geom_xpos[gid]
        snapshot.geom_xmat[gid] = (rot @ original.geom_xmat[gid].reshape(3, 3)).ravel()
        replacement.append((ms, snapshot))
    return tuple(replacement)


def streams(sim, window, cameras):
    moved = [bench.shift(c, F.rotation(F.LARGE)) for c in cameras]
    yield "fixed", window, cameras
    yield "moved", window, moved
    for key, delta, eyes in [("moved", F.LARGE, moved), ("common", -F.LARGE, cameras)]:
        shifted, _ = G.shifted_barriers(sim, window, delta)
        yield "moving_" + key, shifted, eyes
        yield "skirt_" + key, shifted_table(sim, window, delta), eyes


def noise(pixels, seed, style):
    """Generate one fixed draw per eye, exposure and full angular index."""
    P.validate(pixels)
    full = P.WIDE
    holes = style == "holes"
    sigma = 0.50 if holes else 0.23
    result = []
    for eye in range(2):
        selected = pixels[P.eye(pixels) == eye] % full**2
        frames = []
        for i in range(P.BURST):
            rng = np.random.default_rng([seed, 581847, eye, i])
            error = rng.normal(0, sigma, full**2)[selected]
            bias = float(rng.normal(0, 0.0012))
            missing = rng.random(full**2)[selected] < (0.28 if holes else 0.045)
            if holes:
                patch = cv.resize(rng.random((29, 29)), (full, full))
                missing |= patch.ravel()[selected] < 0.15
            frames.append((error, bias, missing))
        result.append(frames)
    return result


def readout(clean, perturbation):
    error, bias, missing = perturbation
    baseline = I.scene.F * 0.12
    disparity = baseline / clean + error
    z = baseline / np.maximum(disparity, 1.0) + bias
    z[missing] = np.nan
    return z.astype(np.float32)


def check(model, snapshot, origin, unit, distances, labels):
    # Geometric validation only. Labels never leave this evaluator.
    model_box = model.geom_type[labels] == int(mj.mjtGeom.mjGEOM_BOX)
    boxes = (labels >= 0) & model_box
    nearest = nearest_box(model, snapshot, origin, unit)
    errors = np.abs(distances[boxes] - nearest[boxes])
    if np.any(
        np.where(distances < 0, np.inf, distances) > nearest + TOLERANCE
    ) or np.any(errors > TOLERANCE):
        raise ValueError("peripheral ray disagrees with analytic intersection")
    return dict(
        total=len(labels), boxes=int(boxes.sum()), max_m=float(errors.max(initial=0))
    )


def expose(model, window, cameras, pixels, draws, *, audit=False):
    """Axial depth in metres, on sparse outer pixels only."""
    P.validate(pixels)
    if len(window) != P.BURST or len(cameras) != 2:
        raise ValueError("invalid exposure sequence")
    out = np.empty((P.BURST, len(pixels)), np.float32)
    checks = []
    for j, c in enumerate(cameras):
        take = P.eye(pixels) == j
        origin, rays_world = P.directions(c, pixels[take])
        origin = I.ORIGIN + origin
        norms = np.linalg.norm(rays_world, axis=1)
        unit = rays_world / norms[:, None]
        for i, (_, snapshot) in enumerate(window):
            distances, labels = rays.cast(model, snapshot, origin, unit)
            if audit:
                checks.append(check(model, snapshot, origin, unit, distances, labels))
            z = distances / norms
            clean = np.where((z > 0.20) & (z < 2.0), z, np.nan)
            out[i, take] = readout(clean, draws[j][i])
    return out, checks


def calibration():
    model, data = empty()
    pixels = P.image_ids()
    cameras = bench.surveyed()
    depth, checks = expose(
        model,
        tuple((i, data) for i in range(P.BURST)),
        cameras,
        pixels,
        noise(pixels, CALIBRATION_SEED, "clear"),
        audit=True,
    )
    return cameras, depth, checks


def alter(pixels, width, which):
    """Angular indexing faults never draw a value from the old central image."""
    if which not in ("none", *SHIFTS):
        raise ValueError("unknown angular offset")
    u, v = P.uv(pixels)
    dx, dy = int(which == "u"), int(which == "v")
    moved = pixels + dx + P.WIDE * dy
    valid = (
        (u + dx < P.WIDE)
        & (v + dy < P.WIDE)
        & P.inside(moved, width)
        & ~P.inside(moved, P.NATIVE)
    )
    return valid, moved[valid]


def selection(plans):
    """Shared coordinates for noise and common pixels across all variants."""
    parts = [
        alter(plan.pixels, width, which)[1]
        for width, plan in plans.items()
        for which in ("none", *SHIFTS)
    ]
    union = np.unique(np.concatenate(parts))
    P.validate(union)
    return union


@dataclass(frozen=True)
class Archive:
    pixels: np.ndarray
    depths: dict
    checks: dict

    def read(self, plan, stream, *, offset="none", eyes=(0, 1)):
        take, pixels = alter(plan.pixels, plan.width, offset)
        where = np.searchsorted(self.pixels, pixels)
        if np.any(where >= len(self.pixels)) or np.any(self.pixels[where] != pixels):
            raise ValueError("unmeasured peripheral pixel")
        depth = np.full((P.BURST, len(plan.pixels)), np.nan, np.float32)
        depth[:, take] = self.depths[stream][:, where]
        depth[:, ~np.isin(P.eye(plan.pixels), eyes)] = np.nan
        return depth


def generate(item, run, obs, cameras, plans, *, audit):
    pixels = selection(plans)
    shared = noise(pixels, item.seed, item.style)
    readings, checks = {}, {}
    for tag, window, eyes in streams(run.sim, obs.window, cameras):
        readings[tag], values = expose(
            run.sim.model, window, eyes, pixels, shared, audit=audit
        )
        if audit:
            checks[tag] = values
    if set(readings) != set(STREAMS):
        raise ValueError("missing peripheral stream")
    return Archive(pixels, readings, checks)
