"""Receding-horizon search for an isolated plant. No transport or device code."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import io
from pathlib import Path

import numpy as np

from rover_dynamics.observations import FUTURE, TRACK
from rover_dynamics.motion import integrate
from rover_dynamics.predict import Model
from rover_dynamics.response import Population
from rover_dynamics.scores import wrapped
from rover_replay.records import parse, digest
from terrain_forecast.observer import Observer, NumPy, Linear
from terrain_forecast.predict import Model as Wheel
from .route import Observation, Gains, reference_plan, wheels, MOVING, INTERVALS

VISUAL = ("height", "ordinary", "paired")
POLICIES = ("feedback", "kinematic", "identified", "adaptive", *VISUAL)
KNOTS = (0, 3, 7, 12, 19)


@dataclass(frozen=True)
class Search:
    candidates: int = 24
    rounds: int = 2
    elites: int = 5
    speed_std: float = 0.105
    turn_std: float = 0.145
    lateral: float = 2.6
    yaw: float = 0.24
    smooth: float = 0.004
    terminal: float = 1.2
    method: str = "sampling"
    damping: float = 0.005
    step: float = 0.02

    def __post_init__(self):
        if (
            type(self.candidates) is not int
            or not 8 <= self.candidates <= 256
            or type(self.rounds) is not int
            or not 1 <= self.rounds <= 5
            or type(self.elites) is not int
            or not 2 <= self.elites <= self.candidates // 2
            or not 0 < self.speed_std <= 0.5
            or not 0 < self.turn_std <= 0.5
            or not 0 < self.lateral <= 10
            or not 0 < self.yaw <= 3
            or not 0 <= self.smooth <= 1
            or not 0 <= self.terminal <= 10
            or self.method not in ("sampling", "least_squares")
            or not 1e-6 <= self.damping <= 1
            or not 0.001 <= self.step <= 0.20
            or (
                self.method == "least_squares" and self.candidates != 4 * len(KNOTS) + 4
            )
        ):
            raise ValueError("predictive search settings")


@dataclass(frozen=True)
class Choice:
    requests: np.ndarray
    predicted: np.ndarray | None
    objective: float | None
    supported: float | None
    missing: str
    candidates: int


def paths(plan):
    """No-slip kinematics for the common reference track."""
    a = plan.astype(float)
    return integrate(
        np.stack(
            [a.mean(2), np.zeros(a.shape[:2]), (a[:, :, 1] - a[:, :, 0]) / TRACK],
            axis=2,
        )
    )


@dataclass(frozen=True)
class Predictors:
    motion: Model | None = None
    prior: Population | None = None
    corrections: dict | None = None
    backend: object = NumPy

    def prepare(self, name, obs):
        if name == "kinematic":
            return lambda u: (paths(u), None), ""
        if name == "identified" and self.prior is not None:
            identified = self.prior.condition(obs.history)
            return lambda u: (identified.predict(u).path, None), ""
        if name == "adaptive" and self.motion is not None:
            local = self.motion.condition(obs.history)
            return lambda u: (local.predict(u).path, None), ""
        if name in VISUAL and self.corrections and name in self.corrections:
            if obs.disparity is None:
                raise ValueError("missing disparity frame")
            observer = Observer.capture(
                self.motion, obs.history, obs.disparity, backend=self.backend
            )

            def forecast(u):
                view = observer.forecast(u, self.corrections[name])
                return view.path, view.support.mean((1, 2))

            return forecast, observer.terrain.reason
        raise ValueError("predictor not loaded")

    @classmethod
    def load(cls, names, motion=None, vision=None, *, native=False):
        if not names or not set(names).issubset(POLICIES):
            raise ValueError("policy selection")
        if set(names) <= set(("feedback", "kinematic")):
            return cls()
        base = Model.load(motion)
        if base.kind != "adaptive":
            raise ValueError("adaptive motion model required")
        prior = None
        if "identified" in names:
            folder = Path(motion)
            info = parse((folder / "model.json").read_bytes())
            data = (folder / "population.npz").read_bytes()
            if digest(data) != info["population"]:
                raise ValueError("changed response filter")
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                prior = Population(**dict(z))
            prior.validate()
        models = {}
        for name in sorted(set(names) & set(VISUAL)):
            loader = Linear if name == "height" else Wheel
            where = Path(vision) / name
            correction = loader.load(where, base_model=base.identity)
            if name == "height":
                if not correction.rule.vision:
                    raise ValueError("camera input disabled")
            else:
                info = parse((where / "model.json").read_bytes())
                if not correction.vision or info["recipe"]["paired"] != (
                    0.5 if name == "paired" else 0.0
                ):
                    raise ValueError("camera model variant")
            models[name] = correction
        backend = NumPy
        if native and models:
            from terrain_forecast.native import Native

            backend = Native()
        return cls(base, prior, models, backend)


@lru_cache(maxsize=1)
def interpolation():
    x = np.eye(len(KNOTS))
    table = np.stack([np.interp(np.arange(FUTURE), KNOTS, v) for v in x], axis=1)
    table.flags.writeable = False
    return table


def residuals(obs, plans, prediction, search):
    if prediction.shape != (len(plans), FUTURE, 3) or not np.isfinite(prediction).all():
        raise ValueError("invalid simulated forecast")
    # Evaluate lateral and longitudinal tracking error in the target frame.
    target = obs.goal.path[1:]
    dx, dy, angle = np.moveaxis(prediction - target, -1, 0)
    c = np.cos(target[:, 2])
    s = np.sin(target[:, 2])
    axes = np.stack(
        (
            dx * c + dy * s,
            np.sqrt(search.lateral) * (dy * c - dx * s),
            np.sqrt(search.yaw) * wrapped(angle),
        ),
        axis=-1,
    )
    prev = np.broadcast_to(obs.history.actions[:, -1:], (len(plans), 1, 2))
    step = np.diff(plans.astype(float), axis=1, prepend=prev)
    terms = np.concatenate(
        [
            axes.reshape(len(step), -1) / np.sqrt(FUTURE),
            np.sqrt(search.terminal) * axes[:, -1],
            np.sqrt(search.smooth) * step.reshape(len(step), -1),
        ],
        axis=1,
    )
    if not np.isfinite(terms).all():
        raise ValueError("invalid candidate cost")
    return terms


def objective(obs, plans, prediction, search):
    return np.square(residuals(obs, plans, prediction, search)).sum(1)


def expand(center, samples, interval):
    """Interpolate corrections to speed and half-difference, then limit wheels."""
    change = np.einsum("tk,bkd->btd", interpolation(), samples)
    center = center.astype(float, copy=False)
    v = center.mean(1) + change[:, :, 0]
    turn = (center[:, 1] - center[:, 0]) * 0.5 + change[:, :, 1]
    plans = wheels(v, turn)
    plans[:, MOVING - interval :] = 0
    return plans.astype("f4")


def knots(plan, center):
    d = plan[:, KNOTS, :].astype(float) - center[None, KNOTS, :]
    return np.stack([d.mean(2), (d[:, :, 1] - d[:, :, 0]) * 0.5], axis=2)


def select(
    name, obs: Observation, bank, seed, *, previous=None, gains=Gains(), search=Search()
):
    """Evaluate a local search over candidate actions at each decision.

    Reuse one historical fit and one camera frame. The best sampled plan is
    evaluated as executed, with the forecast held to a zero request after the
    tracking interval. Only the simulator may apply the first two samples.
    """
    obs.validate()
    base = reference_plan(obs.goal, gains)
    if name == "feedback":
        return Choice(base, None, None, None, "", 1)
    if previous is None:
        shifted = base.copy()
    else:
        if (
            previous.shape != (FUTURE, 2)
            or not np.isfinite(previous).all()
            or np.max(abs(previous)) > 0.950001
        ):
            raise ValueError("invalid previous plan")
        shifted = np.vstack([previous[INTERVALS:], base[-INTERVALS:]])
        shifted[MOVING - obs.goal.interval :] = 0
    view, missing = bank.prepare(name, obs)
    if search.method == "least_squares":
        return least_squares(obs, search, base, shifted, view, missing)
    rng = np.random.default_rng(seed)
    n = search.candidates
    nominal = np.array([search.speed_std, search.turn_std])
    mean = 0.55 * knots(shifted[None], base)[0]
    scale = nominal
    best = None
    for _ in range(search.rounds):
        z = rng.standard_normal(((n + 1) // 2, len(KNOTS), 2))
        proposals = mean + np.vstack([z, -z])[:n] * scale
        proposals[0] = mean
        plans = expand(base, proposals, obs.goal.interval)
        plans[1] = base
        plans[2] = shifted
        plans[3] = 0 if best is None else best.requests
        predicted, support = view(plans)
        values = objective(obs, plans, predicted, search)
        elites = values.argsort(kind="stable")[: search.elites]
        first = elites[0]
        if best is None or values[first] < best.objective:
            best = Choice(
                plans[first].copy(),
                predicted[first].copy(),
                float(values[first]),
                None if support is None else float(support[first]),
                missing,
                n * search.rounds,
            )
        selected = knots(plans[elites], base)
        mean = selected.mean(axis=0)
        scale = np.maximum(nominal * 0.18, selected.std(axis=0))
    return best


def least_squares(obs, search, base, shifted, view, missing):
    """Batched, damped Gauss-Newton over the same five steering knots.

    Only predictions are perturbed. Each probe is evaluated from the same
    measurements. No extra physics step can inform the local Jacobian.
    """
    width = 2 * len(KNOTS)
    z = 0.55 * knots(shifted[None], base)[0].reshape(-1)
    stencil = np.vstack([np.zeros(width), np.eye(width), -np.eye(width)]) * search.step
    trust = np.tile([2 * search.speed_std, 2 * search.turn_std], len(KNOTS))
    count = search.rounds * search.candidates

    def probe(candidates):
        plans = expand(base, candidates.reshape(-1, len(KNOTS), 2), obs.goal.interval)
        predicted, visible = view(plans)
        residual = residuals(obs, plans, predicted, search)
        return residual, plans, predicted, visible

    best = None
    for iteration in range(search.rounds):
        residual, plans, predicted, visible = probe(z + stencil)
        jac = (residual[1 : width + 1] - residual[width + 1 :]) / (2 * search.step)
        gram = jac @ jac.T + np.eye(width) * search.damping
        direction = -np.linalg.solve(gram, jac @ residual[0])
        direction /= max(1.0, float(np.max(abs(direction) / trust)))
        line = z + np.array([1.0, 0.5, 0.25])[:, None] * direction
        if iteration == 0:
            line[2] = 0.0  # common feedback alternative
        other, controls, response, support = probe(line)
        # All 24 evaluated candidates count, including the two-sided probes.
        candidates = np.vstack((z + stencil, line))
        error = np.square(np.vstack((residual, other))).sum(1)
        index = int(error.argmin())
        z = candidates[index]
        if best is None or error[index] < best.objective:
            if index < len(plans):
                i = index
            else:
                i = index - len(plans)
                plans, predicted, visible = controls, response, support
            best = Choice(
                plans[i].copy(),
                predicted[i].copy(),
                float(error[index]),
                None if visible is None else float(visible[i]),
                missing,
                count,
            )
    return best
