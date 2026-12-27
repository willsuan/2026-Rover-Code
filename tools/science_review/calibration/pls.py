"""Single-response partial least squares shared by grouped optical benchmarks."""

import numpy as np


def response_path(train, y, query, components):
    """PLS1 in component order. Project queries using training loadings only."""
    x0 = train.mean(axis=0)
    x = train - x0
    z = query - x0
    target = y - y.mean()
    estimates = np.full(len(z), y.mean())
    path = np.empty((len(z), components))
    limit = min(len(x) - 1, x.shape[1], components)
    tol = np.finfo(float).eps * max(x.shape) * np.linalg.norm(x) * np.linalg.norm(target)
    done = 0
    for k in range(limit):
        w = x.T @ target
        length = np.linalg.norm(w)
        if length <= tol:
            break
        w /= length
        t, tq = x @ w, z @ w
        energy = t @ t
        loading, beta = (x.T @ t) / energy, (target @ t) / energy
        estimates += tq * beta
        path[:, k] = estimates
        done = k + 1
        x -= np.outer(t, loading)
        z -= np.outer(tq, loading)
        target -= t * beta
    # Rank exhaustion, including a constant target, leaves all later fits unchanged.
    path[:, done:] = estimates[:, None]
    return path, done
