"""Small-library comparisons for the four inorganic reference channels.

Rows are observations. The response columns are nonnegative and independently
scaled. No instruments, databases, network or spreadsheet code are used here.
"""

from itertools import combinations
from typing import NamedTuple

import numpy as np


class Candidate(NamedTuple):
    method: str
    detrend: bool = False
    setting: float = 0.0

    @property
    def name(self):
        return self.method + (" + background removal" if self.detrend else "")


def candidates():
    """The order is also the tie-breaker. See PROTOCOL.md for the split."""
    for method, settings in [
        ("Nearest angle", (0,)),
        ("Single standards", (0,)),
        ("Forward fit", (0,)),
        ("Ridge", (1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.1)),
        ("PLS", range(1, 11)),
    ]:
        for detrend in (False, True):
            for setting in settings:
                yield Candidate(method, detrend, setting)


def background(nm, spectra):
    """Remove the best constant and linear background from each individual row."""
    x = nm - nm.mean()
    return (
        spectra
        - spectra.mean(axis=1, keepdims=True)
        - np.outer(np.dot(spectra, x) / np.dot(x, x), x)
    )


def nearest(x, y, samples):
    """Pick one nearest shape and fit its nonnegative scale. No new combinations."""
    norm = np.linalg.norm(x, axis=1)
    if np.any(norm == 0):
        raise ValueError("angle reference has no signal")
    similarity = np.dot(samples, (x / norm[:, None]).T)
    idx = similarity.argmax(axis=1)
    coeff = similarity[np.arange(len(samples)), idx] / norm[idx]
    return y[idx] * np.maximum(0, coeff[:, None])


def single_basis(x, y):
    """Forward fit through zero, one endmember spectrum per component."""
    pure = (y > 0).sum(axis=1) == 1
    design = y[pure]
    if np.any((design**2).sum(axis=0) == 0):
        raise ValueError("each component requires at least one single standard")
    return np.dot(design.T, x[pure]) / (design**2).sum(axis=0)[:, None]


def unmix(basis, samples):
    """Enumerate the faces of a tiny nonnegative least-squares problem."""
    size = len(basis)
    if not 1 <= size <= 4:
        raise ValueError("this study supports one to four components")
    best = np.zeros((len(samples), size))
    residual = np.sum(samples**2, axis=1)
    for n in range(1, size + 1):
        for indices in combinations(range(size), n):
            a = basis[list(indices)]
            coef, _, rank, _ = np.linalg.lstsq(a.T, samples.T, rcond=None)
            if rank != n:
                continue
            solution = coef.T
            loss = np.sum((samples - np.dot(solution, a)) ** 2, axis=1)
            good = (solution >= 0).all(axis=1) & (loss < residual)
            best[good] = 0
            best[np.ix_(good, indices)] = solution[good]
            residual[good] = loss[good]
    return best, np.sqrt(residual)


def ridge(x, y, samples, relative_penalty):
    """Dual form keeps the solve bounded by the number of development rows."""
    gram = np.dot(x, x.T)
    penalty = np.linalg.eigvalsh(gram)[-1] * relative_penalty
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("invalid ridge scale")
    alpha = np.linalg.solve(gram + penalty * np.eye(len(gram)), y)
    return np.dot(np.dot(samples, x.T), alpha)


def pls(x, y, samples, components):
    """PLS2 regression on centered blocks. Deflate queries only with training loadings."""
    result = np.zeros((len(samples), y.shape[1]))
    for _ in range(components):
        u, s, _ = np.linalg.svd(np.dot(x.T, y), full_matrices=False)
        if s[0] < 1e-13:
            break
        w = u[:, 0]
        scores = np.dot(x, w)
        energy = np.dot(scores, scores)
        if energy < 1e-20:
            break
        p = np.dot(scores, x) / energy
        q = np.dot(scores, y) / energy
        projection = np.dot(samples, w)
        result += np.outer(projection, q)
        x = x - np.outer(scores, p)
        y = y - np.outer(scores, q)
        samples = samples - np.outer(projection, p)
    return result


def predict(candidate, nm, x, y, samples):
    if candidate.detrend:
        x, samples = background(nm, x), background(nm, samples)
    if candidate.method == "Nearest angle":
        return nearest(x, y, samples)
    if candidate.method == "Single standards":
        return unmix(single_basis(x, y), samples)[0]
    if candidate.method == "Forward fit":
        coeff = np.linalg.lstsq(np.c_[np.ones(len(y)), y], x, rcond=None)[0]
        return unmix(coeff[1:], samples - coeff[0])[0]
    x0, y0 = x.mean(axis=0), y.mean(axis=0)
    args = (x - x0, y - y0, samples - x0, candidate.setting)
    if candidate.method == "Ridge":
        return np.maximum(0, ridge(*args) + y0)
    if candidate.method == "PLS":
        return np.maximum(0, pls(*args) + y0)
    raise ValueError("unknown candidate")


def pair_folds(y):
    active = y > 0
    if not np.isin(active.sum(1), (1, 2)).all():
        raise ValueError("only singles and pairs can enter development")
    for i, j in combinations(range(y.shape[1]), 2):
        mask = active[:, i] & active[:, j]
        if not mask.any():
            raise ValueError("incomplete pair library")
        yield ~mask, mask


def select(nm, x, y):
    """Hold out each binary combination. Never pass the challenge rows here."""
    scores = {}
    for config in candidates():
        errors = []
        for train, val in pair_folds(y):
            fitted = predict(config, nm, x[train], y[train], x[val])
            errors.append(np.abs(fitted - y[val]))
        scores[config] = float(np.concatenate(errors).mean())
    # Report one development-selected variant per family as well as the winner.
    families = {}
    for candidate in scores:
        old = families.get(candidate.method)
        if old is None or scores[candidate] < scores[old]:
            families[candidate.method] = candidate
    return min(scores, key=scores.get), families, scores
