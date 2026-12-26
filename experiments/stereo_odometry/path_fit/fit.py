"""Robust trajectory fitting and leave-one-section-out comparison."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from . import model

STRENGTHS = (0.003, 0.03)
TRAINING = (8, 21, 22)
HUBER = 1.5


@dataclass(frozen=True)
class Problem:
    family: str
    units: tuple
    scale: float

    @classmethod
    def create(cls, family, routes, *, scale=None):
        if not routes:
            raise ValueError("empty fit")
        if scale is None:
            scale = (
                1.0
                if family == "factory"
                else float(np.median([r.ratio for r in routes]))
            )
        units = tuple(
            (r, model.design(family, r.camera.delta, r.camera.counts)) for r in routes
        )
        return cls(family, units, scale)

    def objective(self, weights, strength=0.0, *, derivatives=False):
        """Pseudo-Huber cost, gradient and positive Gauss–Newton approximation."""
        w = np.asarray(weights, dtype=float)
        value = 0.5 * strength * float(w @ w)
        gradient = strength * w
        hessian = strength * np.eye(len(w))
        for route, design in self.units:
            pos, jac = route.camera.integrate(
                design, self.scale, w, derivatives=derivatives
            )
            for group in (route.lengths, route.turns):
                for target in group:
                    err, j = target.error(pos, jac)
                    weight = 0.5 / (len(self.units) * len(group) * len(err))
                    factor = np.sqrt(1 + (err / HUBER) ** 2)
                    value += weight * HUBER**2 * float((factor - 1).sum())
                    if derivatives:
                        weighted = j.T * (weight / factor)
                        gradient += weighted @ err
                        hessian += weighted @ j
        return value, gradient, hessian


def train(routes, family, strength):
    problem = Problem.create(family, routes)
    w = np.zeros(model.width(family))
    history = []
    reason = "limit"
    if not len(w):
        return model.Correction(family, problem.scale), dict(stop="fixed", loss=[])
    if strength not in STRENGTHS:
        raise ValueError("unknown penalty")
    for _ in range(12):
        base, grad, system = problem.objective(w, strength, derivatives=True)
        if not history:
            history.append(base)
        direction = np.linalg.solve(system, grad)
        if np.linalg.norm(direction) < 1e-7:
            reason = "stationary"
            break
        for power in range(8):
            attempt = w - direction * (0.5**power)
            score = problem.objective(attempt, strength)[0]
            if score < base:
                history.append(score)
                w = attempt
                break
        else:
            reason = "no_descent"
            break
        if base - score < 1e-9:
            reason = "converged"
            break
    correction = model.Correction(family, problem.scale, tuple(w.tolist()))
    return correction, dict(stop=reason, loss=history)


def validate(routes, family, strength):
    folds = {}
    for n in TRAINING:
        training = [routes[k] for k in TRAINING if k != n]
        fitted, trace = train(training, family, strength)
        test = Problem.create(family, (routes[n],), scale=fitted.scale)
        loss = test.objective(fitted.weights)[0]
        folds[str(n)] = dict(scale=fitted.scale, validation=loss, fit=trace)
    return dict(
        family=family,
        strength=strength,
        folds=folds,
        mean=float(np.mean([v["validation"] for v in folds.values()])),
    )


def rank(entry):
    return (entry["mean"], model.width(entry["family"]), -entry["strength"])


def choose(scores):
    expected = {"factory", "scalar", *model.FAMILIES}
    if {v["family"] for v in scores} != expected:
        raise ValueError("incomplete candidates")
    best = {}
    for name in sorted(expected):
        candidates = [v for v in scores if v["family"] == name]
        actual = tuple(sorted(v["strength"] for v in candidates))
        if actual != (STRENGTHS if name in model.FAMILIES else (0.0,)):
            raise ValueError("wrong penalty grid")
        best[name] = min(candidates, key=rank)
    selection = min((best[k] for k in model.ANGULAR), key=rank)
    scalar = best["scalar"]
    count = sum(
        selection["folds"][k]["validation"] <= 0.98 * scalar["folds"][k]["validation"]
        for k in scalar["folds"]
    )
    qualified = count >= 2 and selection["mean"] <= 0.98 * scalar["mean"]
    return dict(
        primary=selection["family"],
        strengths={k: v["strength"] for k, v in best.items()},
        improved_folds=count,
        qualified=qualified,
    )


def compare(routes, *, progress=None):
    if tuple(sorted(routes)) != TRAINING:
        raise ValueError("only development routes allowed")
    scores = []
    for family in ("factory", "scalar", *model.FAMILIES):
        for strength in STRENGTHS if family in model.FAMILIES else (0.0,):
            result = validate(routes, family, strength)
            if progress is not None:
                progress(family, strength, result["mean"])
            scores.append(result)
    choice = choose(scores)
    models = {}
    for family, strength in choice["strengths"].items():
        fitted, trace = train([routes[n] for n in TRAINING], family, strength)
        models[family] = dict(fitted=asdict(fitted), trace=trace)
    return dict(
        groups={str(n): r.describe() for n, r in routes.items()},
        ratios={str(n): r.ratio for n, r in routes.items()},
        validation=scores,
        selection=choice,
        models=models,
    )
