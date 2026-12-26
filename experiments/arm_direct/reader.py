"""Read one stationary RGB-D capture and report diagnostic release estimates."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import cv2 as cv
import numpy as np
from arm_futures import candidates as C
from grasp_revisit import recording as R
from grip_depth import pair_review
from rover_replay.records import canonical, digest, parse

from . import estimate as E, projection as D

MODES = ("analytic", "state", "projected_geometry", "projected")
TOLERANCE_MM = 5.0
STEPS = (1.0, 0.75, 0.5, 0.25)


def marker(value):
    point = np.asarray(value)
    if (
        point.shape != (2,)
        or point.dtype.kind not in "iuf"
        or not np.isfinite(point).all()
        or np.linalg.norm(point) > E.UNIT_MM + 1e-7
    ):
        raise ValueError("marker outside the 12 mm target disk")
    return point.astype(float)


def project(value):
    point = np.asarray(value, float)
    return point / np.maximum(
        1, np.linalg.norm(point, axis=-1, keepdims=True) / D.RADIUS
    )


def fallback(scene, local):
    """Keep the geometric fallback and float32 scaling of the reference path."""
    shifted = scene.actions[: len(scene.bank)] / E.UNIT_MM
    goal = np.asarray(local, dtype=np.float32) / E.UNIT_MM
    cost = np.square(shifted[:, 2:] - goal).sum(-1) / (
        2 * (TOLERANCE_MM / E.UNIT_MM) ** 2
    )
    pick = int(np.argmin(cost))
    center = (shifted[0, 2:] - shifted[0, :2]).astype(float) * E.UNIT_MM
    return pick, center


def checked(scene, offset):
    if not scene.poses or not C.admissible(
        scene.source, offset, scene.poses, scene.obstacles
    ):
        return None
    landing = replace(scene.source.landing, offset_m=tuple(map(float, offset)))
    return replace(scene.source, landing=landing)


def interpolate(scene, index, request):
    original = scene.bank[index]
    if not scene.poses:
        return original, 0.0, 0
    start = np.asarray(original.landing.offset_m)
    world = project(project(request)) @ C.axes(scene.source) / 1000
    for n, t in enumerate(STEPS, 1):
        value = checked(scene, start + t * (world - start))
        if value is not None:
            return value, t, n
    return original, 0.0, len(STEPS)


@dataclass(frozen=True)
class Selection:
    release: object
    fallback: int
    fraction: float
    checked: int
    route: str
    search: str
    rechecked: int
    request_mm: list
    chosen_mm: list
    expected_mm: list
    error_mm: float
    correction_mm: list
    radius_mm: float | None

    def accepted(self, with_radius):
        if self.radius_mm is None:
            raise ValueError("uncertainty requires a fitted release model")
        return self.error_mm + (self.radius_mm if with_radius else 0.0) <= TOLERANCE_MM

    def record(self):
        return {k: v for k, v in vars(self).items() if k != "release"}


def choose(scene, q, model, mode):
    if mode not in MODES or not scene.bank:
        raise ValueError("missing measured release or unsupported mode")
    axes = C.axes(scene.source)
    local = axes @ marker(q)
    index, center = fallback(scene, local)
    if mode in ("state", "projected"):
        estimate = model.predict(scene.state)
        correction, radius = estimate.offset_mm, estimate.radius_mm
    else:
        correction, radius = np.zeros(2), None
    request = local - center - correction
    original, fraction, n = interpolate(scene, index, request)
    release = original
    route = "interpolation" if fraction else "fallback"
    search = "not_requested"
    rechecked = 0

    def command(d):
        return axes @ d.landing.offset_m * 1000

    def error(d):
        return float(np.linalg.norm(command(d) - request))

    if mode in ("projected", "projected_geometry") and scene.poses:
        # Always retain the original line and independently admitted templates.
        alt = min(scene.bank, key=error)
        if error(alt) + 1e-6 < error(release):
            release, route = alt, "template"
        if error(release) <= 1e-6:
            search = "already_centered"
        else:
            space = D.domain(scene.source, scene.poses, scene.obstacles)
            points, search = D.nearest(space, request)
            for candidate in points[: D.MAX_CHECKS]:
                if np.linalg.norm(candidate - request) + 1e-6 >= error(release):
                    break
                rechecked += 1
                arrival = checked(scene, candidate @ axes / 1000)
                if arrival is not None and error(arrival) + 1e-6 < error(release):
                    release, route = arrival, "projection"
                    break
    if (
        not release.proposed
        or not release.landing.allowed
        or release.choice != scene.source.choice
        or release.landing.turn_rad != scene.source.landing.turn_rad
        or release.frames != scene.source.frames
        or error(release) > error(original) + 1e-7
    ):
        raise ValueError("changed grip, orientation or predicted accuracy")
    chosen = command(release)
    expected = chosen + center + correction
    return Selection(
        release,
        index,
        fraction,
        n,
        route,
        search,
        rechecked,
        request.tolist(),
        chosen.tolist(),
        expected.tolist(),
        error(release),
        correction.tolist(),
        radius,
    )


def review(folder, goal):
    q = marker(goal)
    source = folder / "capture.json"
    if source.stat().st_size > 100000:
        raise ValueError("camera metadata too large")
    raw = source.read_bytes()
    spec = parse(raw)
    arrays = pair_review.read_arrays(
        folder / "frames.npz", spec["sha256"], extended=True
    )
    readers = E.Readers.load()
    scene = E.observe(spec, *arrays, readers)
    estimates = {}
    if scene.bank:
        for mode in MODES:
            selected = choose(scene, q, readers.model, mode)
            estimates[mode] = selected.record()
            if selected.radius_mm is not None:
                estimates[mode].update(
                    point_within_5=selected.accepted(False),
                    radius_within_5=selected.accepted(True),
                )
    return dict(
        format="camera-release-review-v1",
        scope="offline-diagnostic",
        approval=False,
        source=spec["source"],
        capture=digest(raw),
        calibration=readers.key,
        profile=E.PROFILE,
        marker_world_mm=q.tolist(),
        grip=R.describe(scene.source),
        release_axes=C.axes(scene.source).tolist() if scene.bank else None,
        choices=estimates,
        templates=len(scene.bank),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--marker-mm", type=float, nargs=2, metavar=("X", "Y"), required=True
    )
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    result = review(a.capture, a.marker_mm)
    print(
        result["grip"]["outcome"], R.save(a.output, canonical(result) + b"\n", a.verify)
    )


if __name__ == "__main__":
    main()
