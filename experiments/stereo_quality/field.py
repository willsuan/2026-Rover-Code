"""Textured stereo simulator. No reference depth, survey or pose reaches the matcher."""

from __future__ import annotations
from dataclasses import dataclass, replace
import cv2 as cv
import numpy as np

from rover_replay.geometry import Pose
from rover_replay.ground import Mount
from rover_replay.ground_trial import Scene, cast, directions
from .data import Images, Stereo

BASELINE = 0.12
LIGHT = ("granular", "dim", "shadow", "repeating")


@dataclass(frozen=True)
class Housing:
    # Hypothetical upper surface of the chassis, sensor above that surface.
    nose_m: float = 0.54
    half_width_m: float = 0.49
    roof_m: float = 0.36


def rig():
    return replace(
        Mount(), pose=Pose(0.08, BASELINE / 2, 0.0), calibration="fixture-pair-v1"
    )


def _high(m):
    c = m.camera
    return replace(
        m,
        camera=replace(
            c,
            width=2 * c.width,
            height=2 * c.height,
            fx=2 * c.fx,
            fy=2 * c.fy,
            cx=c.cx * 2 + 0.5,
            cy=c.cy * 2 + 0.5,
        ),
    )


def _body(m, scene, housing):
    """Mark any pixel whose descending ray intersects the hypothetical deck."""
    x, y, z = directions(m, scene.pitch_bias)
    drop = m.height_m + scene.height_bias - housing.roof_m
    if drop <= 0:
        raise ValueError("fixture_height")
    hit = np.divide(-drop, z, out=np.zeros_like(z), where=z < -0.0001)
    return (
        (hit > 0)
        & (m.pose.x + x * hit <= housing.nose_m)
        & (np.abs(m.pose.y + y * hit) <= housing.half_width_m)
    )


def render(mount: Mount, scene: Scene, style: str, *, body: Housing | None = Housing()):
    if (
        style not in LIGHT
        or mount.roll_rad != 0
        or mount.pose.yaw != 0
        or mount.camera.fx != mount.camera.fy
        or mount.camera.width > 1024
        or mount.camera.height > 768
    ):
        raise ValueError("stereo_fixture")
    rng = np.random.default_rng(scene.seed + 82581)
    # Common world-space texture, sampled independently by each view at twice
    # the output resolution, with an optical low-pass and sensor read noise.
    texture = rng.standard_normal((768, 768), dtype=np.float32)
    sensor = mount.camera

    def view(m, is_right):
        high = _high(m)
        z, (x, y, h) = cast(high, scene)
        ax = x + 0.43 * h
        ay = y - 0.71 * h
        if style == "repeating":
            base = 122.0 + 52 * np.sin(ax * 45.0) * np.cos(ay * 125.0)
        else:
            relief = np.zeros_like(ax)
            for freq, weight in (
                (12.0, 0.40),
                (38.0, 0.65),
                (114.0, 0.85),
                (254.0, 0.67),
            ):
                relief += (
                    cv.remap(
                        texture,
                        ax * freq,
                        ay * freq,
                        cv.INTER_LINEAR,
                        borderMode=cv.BORDER_WRAP,
                    )
                    * weight
                )
            base = 126.0 + relief * 45.0
        if style == "dim":
            base = 11.0 + 0.17 * base
        if style == "shadow":
            base = base * np.where(x + 0.35 * y < 1.62, 0.27, 1.0)
        base = base.astype(np.float32)
        if scene.feature:
            hrel = h - scene.slope * x - scene.cross * y
            base[hrel < -0.06] *= 0.75
            base[hrel > 0.06] *= 1.18
        base[~np.isfinite(z)] = 140.0
        if scene.gap:
            q = scene.gap
            base[(x > q.start) & (x < q.stop) & (y > q.right) & (y < q.left)] = 110.0
        if scene.dropout >= 1.0:
            base.fill(0.0)
        occluded = _body(high, scene, body) if body else np.zeros(z.shape, bool)
        base[occluded] = 30.0
        base = cv.resize(
            base, (sensor.width, sensor.height), interpolation=cv.INTER_AREA
        )
        base = cv.GaussianBlur(base, (3, 3), 0.54)
        if is_right:
            base *= 0.81 if style == "shadow" else 0.96
            base += 3.0
        base += rng.normal(0, 2.6 if style == "dim" else 1.05, base.shape)
        return np.clip(np.rint(base), 0, 255).astype(np.uint8)

    other = replace(mount, pose=Pose(mount.pose.x, mount.pose.y - BASELINE, 0.0))
    camera = Stereo(
        sensor.width, sensor.height, sensor.fx, sensor.cx, sensor.cy, 0.0, BASELINE, 64
    )
    return Images(camera, view(mount, False), view(other, True))


def deck_mask(mount, body=Housing()):
    # Static mask using surveyed mounting geometry only, expanded at boundaries.
    # The matcher never receives the true pitch/height perturbation or feature mask.
    nominal = Scene(0, 0.0, 0.0, None)
    mask = _body(mount, nominal, body)
    return cv.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
