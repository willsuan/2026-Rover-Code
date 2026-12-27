"""Single-response partial least squares shared by grouped optical benchmarks."""

import numpy as np


def checked_dot(a, b):
    """Use BLAS with an explicit check of the computed product.

    On macOS with NumPy 2.0.2, matmul can raise a divide-by-zero exception
    for finite matrix products, including ordinary 451-channel inputs.
    """
    product = np.dot(a, b)
    if not np.isfinite(product).all():
        raise FloatingPointError("Non-finite optical matrix product")
    return product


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
        w = checked_dot(x.T, target)
        length = np.linalg.norm(w)
        if length <= tol:
            break
        w /= length
        t, tq = checked_dot(x, w), checked_dot(z, w)
        energy = checked_dot(t, t)
        loading, beta = checked_dot(x.T, t) / energy, checked_dot(target, t) / energy
        estimates += tq * beta
        path[:, k] = estimates
        done = k + 1
        x -= np.outer(t, loading)
        z -= np.outer(tq, loading)
        target -= t * beta
    # Rank exhaustion, including a constant target, leaves all later fits unchanged.
    path[:, done:] = estimates[:, None]
    return path, done
