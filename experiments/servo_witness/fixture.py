"""Evaluator-only sensing of a stationary virtual receiver after a release."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from unittest.mock import patch
import numpy as np

from optical_release import instrument as I, trial as O
from release_reference import fixture as F, rays, bridge as B
from rover_replay.manip.arm import NAMES
from table_witness import fixture as base, measure as M
from witness_layout import fixture as placement

CASES = (
    "nominal",
    "moved",
    "coupled",
    "common",
    "small",
    "late",
    "request",
    "noisy",
    "noisy_small",
    "glitch",
    "missing",
    "failed",
    "no_request",
    "single",
    "delay40",
    "delay120",
    "skew",
)
LARGE = 0.015
SMALL = 0.005
NOISY = 0.002
RENDERED = ("nominal", "moved", "coupled", "small")


def launch(item, choice):
    """Intercept controller inputs before stepping. Do not derive setpoints from sensors."""
    original = I.Gripper
    log = deque(maxlen=50)

    class Observed(original):
        def step(self, request, *args, **kwargs):
            log.append((self.ms, float(request[0])))
            return super().step(request, *args, **kwargs)

    with patch.object(I, "Gripper", Observed):
        run = I.launch(item, choice.release)
    if not run.sim or not run.witness or not O.verified(run):
        return run, None
    dt = round(1000 * run.sim.dt)
    if len(log) != 50 or any(
        t != run.sim.ms - dt * (50 - j) or y != log[-1][1]
        for j, (t, y) in enumerate(log)
    ):
        raise ValueError("no constant final request")
    return run, dict(
        epoch=1, provenance="held_request", from_ms=log[-1][0], yaw_rad=log[-1][1]
    )


def readings(run, obs, seed):
    packets = []
    for j, (ms, d) in enumerate(obs.window):
        if j == 4:
            q = F.encoders(run.sim, d, seed)
        else:
            rng = np.random.default_rng([seed, 653281, j + 1])
            q = d.qpos[:5] - run.sim.offset + rng.normal(0, F.SIGMA_RAD, 5)
        packets.append(
            dict(
                seq=j + 1,
                epoch=1,
                ms=ms,
                error_ms=0,
                arrival_ms=ms,
                status="ok",
                provenance="measured",
                q_rad=q.tolist(),
            )
        )
    return packets


def report(samples, request, seed, key):
    if key not in CASES:
        raise ValueError("unknown telemetry challenge")
    records = []
    held = None
    if request and key != "no_request":
        offset = LARGE if key in ("request", "common") else 0.0
        held = dict(
            request, through_ms=samples[-1]["ms"], yaw_rad=request["yaw_rad"] + offset
        )
    extra = np.random.default_rng([seed, 885341]).normal(
        0, np.sqrt(NOISY**2 - F.SIGMA_RAD**2), 5
    )
    for j, p in enumerate(samples):
        if (key == "missing" and j == 4) or (key == "single" and j < 4):
            continue
        row = dict(p, q_rad=list(p["q_rad"]))
        if key == "failed" and j == 4:
            row.update(status="failed", q_rad=None)
        elif key == "skew" and j == 4:
            row["ms"] -= 20
        elif key in ("delay40", "delay120"):
            row["arrival_ms"] += 40 if key == "delay40" else 120
        if (
            key in ("coupled", "common")
            or key == "late"
            and j == 4
            or key == "glitch"
            and j == 1
        ):
            row["q_rad"][0] += LARGE
        elif key in ("small", "noisy_small"):
            row["q_rad"][0] += SMALL
        if key in ("noisy", "noisy_small"):
            row["q_rad"][0] += float(extra[j])
        records.append(row)
    return dict(names=list(NAMES), request=held, samples=records)


def rotation(angle):
    origin = B.ORIGIN_MM[:2]
    pivot = M.Change(yaw_rad=angle)
    return M.Change(tuple(map(float, pivot.apply(origin) - origin)), angle)


def rotate_marks(marks, angle):
    transform = rotation(angle)
    out = {}
    for code, xyz in marks.items():
        out[code] = np.column_stack((transform.apply(xyz[:, :2]), xyz[:, 2]))
    return out


def view(key):
    if key in ("late", "common"):
        return "coupled"
    if key == "noisy_small":
        return "small"
    return key if key in RENDERED else "nominal"


def discrepancy(key, change):
    return (
        change.compose(rotation(-LARGE)).distance()
        if key == "moved"
        else change.distance()
    )


@dataclass(frozen=True)
class Exposure:
    depth: np.ndarray
    images: list


def render(item, run, obs, cameras, centers):
    """Reported transforms stay unchanged across all sensor counterfactuals."""
    snapshot = obs.window[-1][1]
    seed = item.seed
    moving = [base.shift(c, rotation(LARGE)) for c in cameras]
    marks = placement.locations(seed, "nominal", centers)
    displaced = rotate_marks(marks, -LARGE)
    error = max(
        float(
            np.abs(
                base.project(c, displaced[k]) - base.project(moving[j], marks[k])
            ).max()
        )
        for j, c in enumerate(cameras)
        for k in marks
    )
    if error > 1e-8:
        raise ValueError("camera and marker projections differ")
    exposures = {}
    for key in RENDERED:
        eyes = moving if key == "moved" else cameras
        if key in ("nominal", "moved"):
            depth = rays.expose(run.sim, obs.window, eyes, seed, item.style)
            layers = [F.layer(run.sim, snapshot, c) for c in eyes]
            if key == "nominal":
                fixed = layers
            printed = marks
        else:
            depth = exposures["nominal"].depth
            layers = fixed
            printed = displaced if key == "coupled" else rotate_marks(marks, -SMALL)
        images = [
            F.render(c, seed, printed, i, layer)[0]
            for i, (c, layer) in enumerate(zip(eyes, layers, strict=True))
        ]
        exposures[key] = Exposure(depth, images)
    return exposures, error
