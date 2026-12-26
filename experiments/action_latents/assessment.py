"""Group-aware metrics and held-out calibration for passive review."""

from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

from contact_study import metrics, screen
from rover_dynamics.scores import wrapped
from terrain_forecast.decisions import GOALS, choose, cost


@dataclass(frozen=True)
class Forecast:
    state: np.ndarray  # x, y, heading, slip proxy and peak tilt per phase
    probability: np.ndarray
    policy: np.ndarray | None = None
    search: np.ndarray | None = None
    scale: np.ndarray | None = None

    def check(self, n):
        if (
            n < 1
            or any(
                x is not None and (not isinstance(x, np.ndarray) or x.dtype.kind != "f")
                for x in vars(self).values()
            )
            or self.state.shape != (n, 7, 4, 5)
            or self.probability.shape != (n, 7)
        ):
            raise ValueError("forecast layout")
        if (
            (self.probability < 0).any()
            or (self.probability > 1).any()
            or any(
                x is not None and not np.isfinite(x).all() for x in vars(self).values()
            )
        ):
            raise ValueError("invalid forecast")
        if any(
            x is not None and x.shape != (n, len(GOALS), 7)
            for x in (self.policy, self.search)
        ):
            raise ValueError("goal layout")
        if self.policy is not None and (
            (self.policy < 0).any()
            or (self.policy > 1).any()
            or not np.allclose(self.policy.sum(-1), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError("invalid policy probabilities")
        if self.scale is not None and (
            self.scale.shape != (n, 7, 4) or (self.scale <= 0.0).any()
        ):
            raise ValueError("uncertainty scale")
        return self

    @property
    def endpoints(self):
        return self.state[:, :, -1, :3]

    def ranks(self):
        methods = {"endpoint": cost(self.endpoints)}
        if self.policy is not None:
            methods["direct"] = -self.policy
        if self.search is not None:
            methods["latent"] = self.search
        return methods


def ensemble(members):
    if len(members) < 2:
        raise ValueError("need independent fits")
    n = len(members[0].state)
    for m in members:
        m.check(n)

    def combine(key):
        return np.mean([getattr(m, key) for m in members], axis=0)

    if any(m.policy is None or m.search is None for m in members):
        raise ValueError("missing ensemble actor")
    means = combine("state")
    spread = np.stack([m.state[..., :2] - means[..., :2] for m in members])
    scale = 0.02 + np.sqrt(np.square(spread).sum(-1).mean(0))
    return Forecast(
        means, combine("probability"), combine("policy"), combine("search"), scale
    ).check(n)


def stats(values):
    v = np.asarray(values, dtype=float)
    if not np.isfinite(v).all():
        raise ValueError("nonfinite statistics")
    if not v.size:
        return None
    return dict(
        mean=float(v.mean()),
        median=float(np.median(v)),
        p95=float(np.quantile(v, 0.95)),
        maximum=float(v.max()),
    )


def retrieval(prediction, measured):
    """Which of seven executed futures matches each prediction? Split exact ties."""
    if (
        prediction.ndim != 4
        or prediction.shape != measured.shape
        or prediction.shape[1:3] != (7, 4)
        or not np.isfinite(prediction).all()
        or not np.isfinite(measured).all()
    ):
        raise ValueError("embedding layout")
    distances = np.square(
        prediction[:, :, None].astype(float) - measured[:, None]
    ).mean((-1, -2))
    matched = distances.diagonal(axis1=1, axis2=2)
    best = distances.min(-1, keepdims=True)
    acc = (matched == best[..., 0]) / (distances == best).sum(-1)
    off = distances[:, ~np.eye(7, dtype=bool)]
    return dict(
        top1=float(acc.mean()),
        chance=1 / 7,
        correct_mse=float(matched.mean()),
        wrong_mse=float(off.mean()),
        n_starts=len(prediction),
    )


def concordance(score, hit):
    difference = score[:, :, None] - score[:, None, :]
    informative = hit[:, :, None] & ~hit[:, None, :]
    n = informative.sum((1, 2))
    count = (((difference > 0) + 0.5 * (difference == 0)) * informative).sum((1, 2))
    keep = n > 0
    return dict(
        starts=int(keep.sum()),
        mean=float(np.mean(count[keep] / n[keep])) if keep.any() else None,
    )


def accuracy(prediction, actual, contact):
    prediction.check(len(actual))
    if actual.shape != prediction.state.shape:
        raise ValueError("target shape")
    delta = prediction.state.astype(float) - actual
    dist = np.linalg.norm(delta[..., :2], axis=-1)
    prob = prediction.probability
    wrong = np.roll(prediction.state, 3, axis=1).astype(float) - actual
    swapped = np.roll(prob, 3, axis=1)
    return dict(
        endpoint_m=stats(dist[:, :, -1]),
        path_m=stats(dist),
        heading_rad=stats(abs(wrapped(delta[:, :, -1, 2]))),
        slip_m=stats(abs(delta[:, :, -1, 3])),
        peak_tilt_rad=stats(abs(delta[..., 4])),
        risk={
            **metrics.probability(prob, contact),
            **metrics.discrimination(prob, contact),
        },
        sibling_ordering=concordance(prob, contact),
        wrong_request=dict(
            endpoint_m=stats(np.linalg.norm(wrong[:, :, -1, :2], axis=-1)),
            slip_m=stats(abs(wrong[:, :, -1, 3])),
            brier=float(np.mean((swapped - contact) ** 2)),
            sibling_ordering=concordance(swapped, contact),
        ),
    )


def check_physical(prediction, actual):
    prediction.check(len(actual))
    if actual.shape != prediction.state.shape or not np.isfinite(actual).all():
        raise ValueError("invalid physical targets")


def radius_level(prediction, actual):
    """90% simultaneous radius for all 28 position errors in one start."""
    n = len(actual)
    check_physical(prediction, actual)
    distances = np.linalg.norm(
        prediction.state[..., :2].astype(float) - actual[..., :2], axis=-1
    )
    scale = prediction.scale if prediction.scale is not None else 1.0
    worst = (distances / scale).max((1, 2))
    rank = math.ceil(0.9 * (n + 1))
    if rank > n:
        raise ValueError("at least nine calibration starts")
    return dict(
        n=n,
        rank=rank,
        q=float(np.partition(worst, rank - 1)[rank - 1]),
        relative=prediction.scale is not None,
    )


def intervals(prediction, actual, level):
    check_physical(prediction, actual)
    if (
        level["relative"] != (prediction.scale is not None)
        or level["n"] < 9
        or level["rank"] != math.ceil(0.9 * (level["n"] + 1))
        or not math.isfinite(level["q"])
        or level["q"] < 0
    ):
        raise ValueError("incompatible uncertainty calibration")
    distances = np.linalg.norm(
        prediction.state[..., :2].astype(float) - actual[..., :2], axis=-1
    )
    width = (
        prediction.scale.astype(float) * level["q"]
        if level["relative"]
        else np.full_like(distances, level["q"])
    )
    ok = distances <= width
    return dict(
        starts=len(actual),
        covered_starts=int(ok.all((1, 2)).sum()),
        fraction=float(ok.all((1, 2)).mean()),
        point_coverage=float(ok.mean()),
        radius_m=stats(width),
    ), width


def admit(probability, supported, threshold):
    return screen.Threshold(**threshold).admitted(probability, supported)


def calibrate(prediction, supported, actual, contact):
    return dict(
        radius=radius_level(prediction, actual),
        levels={
            str(percent): vars(
                screen.calibrate(prediction.probability, supported, contact, percent)
            )
            for percent in screen.LEVELS
        },
    )


def decide(ranks, allowed):
    """A missing option set always yields −1. Equal costs prefer the middle."""
    if (
        ranks.shape != (len(allowed), len(GOALS), 7)
        or allowed.dtype != np.bool_
        or allowed.shape != (len(ranks), 7)
        or not np.isfinite(ranks).all()
    ):
        raise ValueError("decision tensor")
    finite = ranks.astype(float)
    sentinel = finite.max(axis=2, keepdims=True) + 1.0
    if np.any(sentinel <= finite.max(axis=2, keepdims=True)):
        raise ValueError("cost out of range")
    value = choose(np.where(allowed[:, None, :], finite, sentinel))
    return np.where(allowed.any(1)[:, None], value, -1)


def choices(ranks, allowed, actual, hit):
    if (
        actual.shape != (len(allowed), 7, 4, 5)
        or hit.shape != allowed.shape
        or hit.dtype != np.bool_
        or not np.isfinite(actual).all()
    ):
        raise ValueError("outcome alignment")
    idx = decide(ranks, allowed)
    live = idx >= 0
    # Never index with −1. Temporary index zero is masked from every statistic.
    safe_idx = np.where(live, idx, 0)
    eligible = (~hit).any(1)
    positive = hit.any(1)
    leak = (hit & allowed).any(1)
    struck = live & np.take_along_axis(hit, safe_idx, axis=1)
    clean = live & ~struck
    endpoints = actual[:, :, -1, :3]
    scores = cost(endpoints)
    achieved = np.take_along_axis(scores, safe_idx[:, :, None], axis=2)[:, :, 0]
    best = np.where(hit[:, None, :], np.inf, scores).min(-1)
    delta = endpoints[np.arange(len(hit))[:, None], safe_idx] - GOALS[None]
    position = np.linalg.norm(delta[..., :2], axis=-1)
    heading = abs(wrapped(delta[..., 2]))
    complete = clean & (position <= 0.15) & (heading <= np.pi / 12)
    useful = clean & eligible[:, None] & (achieved <= best + 0.05)

    def summary(goals):
        available = eligible[:, None] & np.ones_like(live[:, goals])
        ok = clean[:, goals]
        held = ~live[:, goals]
        return dict(
            requests=int(ok.size),
            available=int(available.sum()),
            holds=int(held.sum()),
            unnecessary_holds=int((held & available).sum()),
            strikes=int(struck[:, goals].sum()),
            clean=int(ok.sum()),
            terminal=int(complete[:, goals].sum()),
            useful=int(useful[:, goals].sum()),
            mean_excess_m=float(np.mean((achieved[:, goals] - best[:, goals])[ok]))
            if ok.any()
            else None,
        )

    total = dict(
        starts=len(hit),
        positive=int(positive.sum()),
        leaks=int(leak.sum()),
        admissions=int(allowed.sum()),
        leaked_plans=int((hit & allowed).sum()),
        primary=summary(slice(0, 1)),
        offset=summary(slice(1, None)),
    )
    return total, dict(
        selected=idx,
        held=~live,
        strike=struck,
        terminal=complete,
        useful=useful,
        leak=leak,
    )


def paired(candidate, previous, *, seed=4499, draws=4000):
    """Bootstrap complete starts, retaining all dependent choices."""
    n = len(candidate["held"])
    if n < 1 or type(draws) is not int or draws < 1:
        raise ValueError("bootstrap size")
    rng = np.random.default_rng(seed)
    columns = {}
    for key in ("useful", "strike", "terminal", "held"):
        if any(
            x[key].shape != (n, len(GOALS)) or x[key].dtype != np.bool_
            for x in (candidate, previous)
        ):
            raise ValueError("mismatched pairing")
        change = candidate[key].astype(float) - previous[key].astype(float)
        columns[key] = change[:, 0]
        columns[key + "_offset"] = change[:, 1:].mean(1)
    values = np.column_stack(list(columns.values()))
    replicates = []
    for first in range(0, draws, 64):
        ids = rng.integers(0, n, size=(min(64, draws - first), n))
        replicates.append(values[ids].mean(axis=1))
    boot = np.concatenate(replicates)
    return {
        name: dict(
            delta=float(v.mean()),
            lo=float(np.quantile(boot[:, i], 0.025)),
            hi=float(np.quantile(boot[:, i], 0.975)),
            gain=int((v > 0).sum()),
            loss=int((v < 0).sum()),
        )
        for i, (name, v) in enumerate(columns.items())
    }
