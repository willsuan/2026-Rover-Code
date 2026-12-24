"""A penalized logistic comparator with fit-only scaling, selected on dev."""

from __future__ import annotations

import numpy as np
from .predict import FEATURE_DIM, logistic


def penalty(problem, target, beta, lam):
    f = problem @ beta
    loss = np.logaddexp(0.0, f) - target * f
    return float(loss.mean() + 0.5 * lam * (beta[1:] @ beta[1:]))


def coefficients(summary, labels, lam):
    if (
        summary.ndim != 2
        or summary.shape != (len(labels), FEATURE_DIM)
        or labels.ndim != 1
        or labels.dtype != np.bool_
        or not labels.any()
        or labels.all()
        or not np.isfinite(summary).all()
        or not 1e-8 <= lam <= 10
    ):
        raise ValueError("logistic training data or penalty")
    x = summary.astype(float)
    means = x.mean(0)
    scale = np.maximum(x.std(0), 0.005)
    x = np.column_stack((np.ones(len(x)), (x - means) / scale))
    rate = labels.mean()
    beta = np.zeros(x.shape[1])
    beta[0] = np.log(rate / (1.0 - rate))
    normal = np.eye(len(beta)) * (lam * len(x))
    normal[0, 0] = 0.0
    for _ in range(60):
        v = x @ beta
        p = np.exp(-np.logaddexp(0.0, -v))
        grad = (p - labels) @ x + normal @ beta
        if np.max(abs(grad)) < 1e-8 * len(x):
            break
        hessian = (x.T * (p * (1 - p))) @ x + normal
        delta = np.linalg.solve(hessian, grad)
        step = 1.0
        current = penalty(x, labels, beta, lam)
        # The equations above use the sum of losses. The line-search
        # objective is the mean, so the slope needs the same normalization.
        decrease = float(grad @ delta) / len(x)
        while step >= 2.0**-24:
            candidate = beta - step * delta
            if penalty(x, labels, candidate, lam) <= current - 1e-4 * step * decrease:
                beta = candidate
                break
            step *= 0.5
        else:
            raise ValueError("logistic line search")
    else:
        raise ValueError("logistic convergence")
    return dict(mean=means, scale=scale, coefficient=beta)


def fit(train, dev):
    a = train.scores.reshape(-1, FEATURE_DIM)
    b = dev.scores.reshape(-1, FEATURE_DIM)
    curves = []
    best = None
    best_value = None
    for lam in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1):
        w = coefficients(a, train.contact.ravel(), lam)
        prediction = logistic(b, w)
        value = float(np.square(prediction - dev.contact.ravel()).mean())
        curves.append(dict(penalty=lam, brier=value))
        if best is None or value < best_value:
            best = w
            best_value = value
    return best, curves
