"""Independent geometric screen for release choices at the same grasp.

The proposal stage receives only a calibrated camera record and frozen
readers. Neither the destination marker nor a simulated future can change
the available commands. The proposal interface has no actuator endpoint.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np
from active_grasp import precise as P, rays
from grip_depth import clearance, placement
from grasp_revisit.policy import Inspection
from grip_depth.contact import DESTINATION
from low_obstacles.geometry import Basis

K = 6
STENCIL = ((0.0, 0.0), (0.012, 0.0), (-0.012, 0.0), (0.0, 0.012), (0.0, -0.012))
# Project the observed shaft and its surroundings to a small metric crop.
X, Y = np.meshgrid((np.arange(48) - 35.5) * 0.004, (np.arange(16) - 7.5) * 0.004)
IMAGE = (2, 4, *X.shape)
STATE = 22
HISTORY = (12, 6)


def crop(v, rgb, z, frame, model):
    x, y = frame.table(X, Y)
    grid = np.stack([x - 0.500, y - 0.083, np.full_like(x, 0.032)], -1)
    p = grid @ v.rig.rotation.T + v.rig.translation
    u, w = np.moveaxis(
        np.rint(79.5 + v.image.focal * p[..., :2] / p[..., 2:]).astype(int), -1, 0
    )
    inside = (u >= 0) & (w >= 0) & (u < 160) & (w < 160)
    u, w = u.clip(0, 159), w.clip(0, 159)
    q = rays.observe(z, v.image.focal, v.rig)
    h = q.height(rays.features(q, rgb).estimate("learned", model))
    supported = inside & q.valid[w, u] & np.isfinite(v.image.depth[w, u])
    image = rgb.mean(0, dtype=np.float32)
    color = image[w, u] - np.median(image[::5, ::5], axis=(0, 1))
    layer = np.stack(
        (
            h[w, u] / 0.032,
            q.count[w, u] / len(z),
            color.mean(-1) / 80.0,
            np.linalg.norm(color - color.mean(-1, keepdims=True), axis=-1) / 80.0,
        )
    )
    return np.where(supported, layer, 0.0).clip(-3.0, 3.0).astype(np.float16)


def telemetry(prefix):
    """Use slide travel, servo efforts and trim from close through departure.

    Sensors computed from the item state are excluded, even when available
    in the simulated custody log. All inputs are simulated actuator channels.
    """
    if (
        not prefix
        or prefix[-1][1] != "depart"
        or any(r[1] in ("travel", "arrive", "opening", "verify") for r in prefix)
    ):
        raise ValueError("not the common lift")
    first = next(i for i, r in enumerate(prefix) if r[1] == "close")
    pose = []
    for i in np.rint(np.linspace(first, len(prefix) - 1, HISTORY[0])).astype(int):
        p = prefix[i]
        left, right = p[8:10]
        left_n, right_n, trim = p[13:16]
        # Gap relative to the nominal handle width. The 70 mm open gap
        # loses 32 mm to the nominal handle. Servo effort is not pad force.
        pose.append(
            [
                (0.038 - left - right) / 0.005,
                (left - right) / 0.005,
                (0.5 * (left_n + right_n) - 9.2) / 2.0,
                (left_n - right_n) / 2.0,
                trim / 0.003,
                (p[0] - prefix[-1][0]) / 1000.0,
            ]
        )
    out = np.asarray(pose, dtype=np.float32)
    if out.shape != HISTORY or not np.isfinite(out).all():
        raise ValueError("malformed lift")
    return out.clip(-5.0, 5.0)


def axes(d):
    a = P.axis(d.choice.pick.chosen.angle + d.landing.turn_rad)
    return np.array([a, [-a[1], a[0]]])


def admissible(d, offset, poses, obstacles):
    """Original release bounds and all three center hypotheses."""
    pick = d.choice.pick
    turn = d.landing.turn_rad
    if (
        len(poses) != 3
        or poses[0] != (0.0, pick)
        or np.shape(offset) != (2,)
        or not np.isfinite(offset).all()
        or not np.isfinite(obstacles).all()
        or np.linalg.norm(offset) > 0.020
        or np.linalg.norm(placement.adjustment(pick, turn) + offset) > 0.039
    ):
        return False
    for delta, alt in poses:
        center = np.array(DESTINATION)
        center[:2] += offset + axes(d)[0] * delta
        result = placement.orientation(obstacles, alt, center, turn, 0)
        if not result.allowed or result.offset_m != (0.0, 0.0):
            return False
    return True


def options(d, estimate, poses, obstacles, uncorrected=None):
    """Retain the already checked release, then try up to five new sites."""
    bank = [d]
    original = np.asarray(d.landing.offset_m)
    if uncorrected is not None:
        prior = np.asarray(uncorrected.landing.offset_m)
        if np.linalg.norm(prior - original) >= 0.003 and admissible(
            d, prior, poses, obstacles
        ):
            bank.append(uncorrected)
    for q in STENCIL:
        if len(bank) == K:
            break
        target = (np.asarray(q) - [estimate.center_m, 0.0]) @ axes(d)
        for factor in (1.0, 0.75, 0.5, 0.25):
            trial = original + factor * (target - original)
            if any(np.linalg.norm(trial - v.landing.offset_m) < 0.003 for v in bank):
                continue
            if admissible(d, trial, poses, obstacles):
                offset = tuple(map(float, trial))
                bank.append(replace(d, landing=replace(d.landing, offset_m=offset)))
                break
    return tuple(bank)


@dataclass(frozen=True)
class Proposal:
    source: Inspection
    bank: tuple[Inspection, ...]
    images: np.ndarray
    state: np.ndarray
    actions: np.ndarray

    def __post_init__(self):
        d = self.source
        if (
            not 0 <= len(self.bank) <= K
            or d.proposed != bool(self.bank)
            or self.images.shape != IMAGE
            or self.state.shape != (STATE,)
            or self.actions.shape != (K, 4)
            or not np.isfinite(self.actions).all()
            or not np.isfinite(self.images).all()
            or not np.isfinite(self.state).all()
            or self.actions[len(self.bank) :].any()
            or self.bank
            and self.bank[0] != d
        ):
            raise ValueError("inconsistent proposal")
        for other in self.bank:
            if (
                not other.proposed
                or other.choice != d.choice
                or d.frames != other.frames
                or (
                    other.landing.turn_rad != d.landing.turn_rad
                    or np.linalg.norm(other.landing.offset_m) > 0.020001
                )
            ):
                raise ValueError("different grasp, heading or timing")
        for i, option in enumerate(self.bank):
            offset = axes(d) @ option.landing.offset_m
            if not np.allclose(
                self.actions[i, :2], offset * 1000, rtol=0, atol=1.0e-5
            ) or any(
                np.linalg.norm(self.actions[i, :2] - q[:2]) < 2.999
                for q in self.actions[:i]
            ):
                raise ValueError("inconsistent release list")


def propose(spec, rgb, z, readers):
    bundle = readers.bundle
    plan = P.inspect(spec, rgb, z, bundle, readers.thresholds, readers.offsets)
    # Slot zero is the exact independent measured-tail release policy.
    d = plan.choices["placed"]
    actions = np.zeros((K, 4), np.float32)
    if not d.proposed:
        return Proposal(
            d, (), np.zeros(IMAGE, np.float16), np.zeros(STATE, np.float32), actions
        )
    pair, color, depth = P.window(spec, rgb, z, d)
    pick = d.choice.pick
    chosen = pick.chosen
    yaw = chosen.angle
    frame = Basis(*pick.anchor.point[:2], yaw)
    images = np.stack(
        [crop(v, color[i], depth[i], frame, bundle.model) for i, v in enumerate(pair)]
    )
    est = plan.estimates["learned"]
    direct = plan.estimates["direct"]
    bank = (d,)
    if est is not None and abs(est.center_m) <= 0.040 and est.radius_m <= 0.012:
        points = clearance.cloud(pair)
        extra = bundle.readers[2].observe(pair, color, depth).obstacles("color")
        poses, obstacles = P.envelope(points, extra, d, est)
        bank = options(d, est, poses, obstacles, plan.choices["lever"])
    center = est or plan.estimates["anchor"]
    axial, lateral = frame.coordinates(*chosen.point[:2])
    state = np.array(
        [
            (chosen.point[0] - 0.50) / 0.10,
            (chosen.point[1] - 0.083) / 0.10,
            math.cos(yaw),
            math.sin(yaw),
            d.landing.turn_rad,
            axial / 0.030,
            lateral / 0.004,
            (axial - center.center_m) / 0.030,
            center.center_m / 0.012,
            center.radius_m / 0.004,
            est is not None,
            direct is not None,
            (direct.center_m - center.center_m) / 0.002 if direct else 0.0,
            chosen.index,
            d.frames == 9,
            np.isnan(depth).mean(),
            d.choice.axis_error / 0.04,
            d.choice.cross_error / 0.005,
            d.choice.gap / 0.020,
            pick.score / 10.0,
            math.log1p(d.landing.obstacles) / 5.0,
            d.prior_cluster or 0,
        ],
        dtype=np.float32,
    )
    for i, q in enumerate(bank):
        offset = axes(d) @ q.landing.offset_m
        # Command and the geometric endpoint prediction, both in local mm.
        actions[i] = np.r_[offset, offset + [center.center_m, 0.0]] * 1000
    return Proposal(d, bank, images, state.clip(-5.0, 5.0), actions)
