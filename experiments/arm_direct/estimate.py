"""Camera-only release state and fitted offset. No actuator input is required."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import io
import math

import numpy as np
from active_grasp import bundles, confirm, precise as P, tail_fit
from arm_futures import candidates as C
from grip_depth import clearance
from rover_replay.records import digest, parse

# Reuse the existing synthetic fit exactly. Include no second set of weights.
PROFILE = "a67e3cc70ce92699bf5fe5b4dd54cbcc4cf57f3cdc0449c0d0a0df1ada6168ae"
WEIGHTS = Path(C.__file__).with_name("weights")
UNIT_MM = 12.0


def kernel(x, y):
    dot = x @ y.T
    a = np.square(x).sum(1)
    b = np.square(y).sum(1)
    d = np.sqrt(3.0 * np.maximum(0.0, a[:, None] + b[None, :] - 2.0 * dot))
    return (1 + dot) + (1 + d) * np.exp(-d)


@dataclass(frozen=True)
class Estimate:
    offset_mm: np.ndarray
    radius_mm: float


@dataclass(frozen=True)
class StateModel:
    mean: np.ndarray
    dev: np.ndarray
    fit: np.ndarray
    coefficients: np.ndarray
    lower_inv: np.ndarray
    multiplier: float
    penalty: float

    @classmethod
    def read(cls, calibration, folder=WEIGHTS):
        raw = (folder / "bias.json").read_bytes()
        if digest(raw) != PROFILE:
            raise ValueError("expected issued synthetic state profile")
        info = parse(raw)
        packed = (folder / "bias.npz").read_bytes()
        if (
            calibration != info["prior"]["calibration"]
            or digest(packed) != info["weights"]
        ):
            raise ValueError("different training calibration or weights")
        with np.load(io.BytesIO(packed), allow_pickle=False) as archive:
            # The fitted archive is shared with the training code. Only the
            # camera columns participate in this kernel and prediction.
            mean = archive["mean"][: C.STATE].copy()
            dev = archive["dev"][: C.STATE].copy()
            fit = archive["features"][:, : C.STATE] / math.sqrt(C.STATE)
            coefficients = archive["state"]
        penalty = info["penalty"]
        gram = kernel(fit, fit) + penalty * np.eye(len(fit))
        inverse = np.linalg.solve(np.linalg.cholesky(gram), np.eye(len(fit)))
        for a in (mean, dev, fit, coefficients, inverse):
            a.flags.writeable = False
        return cls(
            mean,
            dev,
            fit,
            coefficients,
            inverse,
            info["limits"]["state"]["multiplier_mm"],
            penalty,
        )

    def predict(self, state):
        if (
            state.shape != (C.STATE,)
            or state.dtype != np.float32
            or not np.isfinite(state).all()
            or (abs(state) > 5).any()
        ):
            raise ValueError("incomplete camera state")
        xy = ((state[None].astype(float) - self.mean) / self.dev).clip(
            -5, 5
        ) / math.sqrt(C.STATE)
        weights = kernel(xy, self.fit)
        correction = weights @ self.coefficients
        projected = weights @ self.lower_inv.T
        variance = 2.0 + self.penalty + np.square(xy).sum() - np.square(projected).sum()
        if not np.isfinite(variance) or variance < self.penalty - 1e-7:
            raise ValueError("invalid common offset scale")
        return Estimate(correction[0], float(math.sqrt(variance) * self.multiplier))


@dataclass(frozen=True)
class Readers:
    bundle: bundles.Bundle
    thresholds: dict
    offsets: dict
    key: str
    model: StateModel

    @classmethod
    def load(cls):
        root = bundles.ROOT.parent
        thresholds, key = confirm.limits(root / "confirmation.json")
        offsets, identity = tail_fit.load(root / "offsets.json", key)
        return cls(
            bundles.load(), thresholds, offsets, identity, StateModel.read(identity)
        )


@dataclass(frozen=True)
class Scene:
    source: object
    bank: tuple
    state: np.ndarray
    actions: np.ndarray
    poses: tuple
    obstacles: np.ndarray

    @classmethod
    def hold(cls, source):
        if source.proposed:
            raise ValueError("grip present at hold")
        return cls(
            source,
            (),
            np.zeros(C.STATE, np.float32),
            np.zeros((C.K, 4), np.float32),
            (),
            np.empty((0, 2)),
        )

    def __post_init__(self):
        if (
            self.source.proposed != bool(self.bank)
            or len(self.bank) > C.K
            or self.bank
            and self.bank[0] != self.source
            or self.state.shape != (C.STATE,)
            or self.actions.shape != (C.K, 4)
            or self.obstacles.ndim != 2
            or self.obstacles.shape[1] != 2
            or not all(
                np.isfinite(v).all() for v in (self.state, self.actions, self.obstacles)
            )
            or len(self.poses) not in (0, 3)
        ):
            raise ValueError("inconsistent measured release")
        for d in self.bank:
            if (
                not d.proposed
                or d.choice != self.source.choice
                or d.landing.turn_rad != self.source.landing.turn_rad
                or d.frames != self.source.frames
            ):
                raise ValueError("changed grip or heading")
        for data in (self.state, self.actions, self.obstacles):
            data.flags.writeable = False


def encode(d, bank, estimates, depth):
    """Implement the frozen 22-value state and 4-value command ABI without crops."""
    pick = d.choice.pick
    chosen = pick.chosen
    yaw = chosen.angle
    frame = C.Basis(*pick.anchor.point[:2], yaw)
    axial, lateral = frame.coordinates(*chosen.point[:2])
    est = estimates["learned"]
    center = est or estimates["anchor"]
    direct = estimates["direct"]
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
    actions = np.zeros((C.K, 4), np.float32)
    for i, option in enumerate(bank):
        shift = C.axes(d) @ option.landing.offset_m
        actions[i] = np.r_[shift, shift + [center.center_m, 0]] * 1000
    return state.clip(-5.0, 5.0), actions


def observe(spec, rgb, depth, readers):
    """Reuse registered rays and the measured envelope within one request."""
    b = readers.bundle
    confirm.validate(readers.thresholds)
    if set(readers.offsets) != set(P.tail.METHODS):
        raise ValueError("missing release calibration")
    parent, views = P.prior(spec, rgb, depth, b, readers.thresholds)
    if not parent.proposed:
        return Scene.hold(parent)
    pair, color, z = views
    measured = P.tail.observe(pair, color, z, parent.choice.pick, b.model)
    estimates = {k: readers.offsets[k].apply(v) for k, v in measured.items()}
    est = estimates["learned"]
    keeper = P.balance(parent, est)
    if not keeper.proposed:
        return Scene.hold(keeper)
    source = keeper
    poses, obs = (), np.empty((0, 2))
    bank = (keeper,)
    if est is not None and abs(est.center_m) <= 0.040 and est.radius_m <= 0.012:
        points = clearance.cloud(pair)
        extra = b.readers[2].observe(pair, color, z).obstacles("color")
        poses, obs = P.envelope(points, extra, keeper, est)
        source = P.corrected(keeper, est.center_m, poses, obs)
        bank = C.options(source, est, poses, obs, keeper)
    state, actions = encode(source, bank, estimates, z)
    return Scene(source, bank, state, actions, tuple(poses), obs)
