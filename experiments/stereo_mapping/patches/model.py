"""A bounded robust affine residual and a median-bias control."""

from dataclasses import dataclass

import numpy as np

from .. import quality, rays


@dataclass(frozen=True)
class Controls:
    center: np.ndarray
    spread: np.ndarray
    affine: np.ndarray
    median: np.ndarray

    def __post_init__(self):
        n = len(rays.INPUT)
        for value, size in (
            (self.center, n),
            (self.spread, n),
            (self.affine, n + 1),
            (self.median, 1),
        ):
            if (
                value.shape != (size,)
                or value.dtype != np.float32
                or not np.isfinite(value).all()
                or np.max(np.abs(value)) > 1e4
            ):
                raise ValueError("invalid correction parameters")
        if self.spread.min() < 1e-5:
            raise ValueError("invalid correction scales")

    def predict(self, samples):
        z = np.clip((samples - self.center) / self.spread, -6, 6)
        delta = z @ self.affine[:-1] + self.affine[-1]
        d = samples[:, quality.D]
        return {
            "median": np.maximum(d + np.clip(self.median[0], -0.75, 0.75), 0.1),
            "affine": np.maximum(d + np.clip(delta, -0.75, 0.75), 0.1),
        }

    def export(self):
        return {k: value.tolist() for k, value in vars(self).items()}


def fit(samples, targets):
    from ..train import normalize

    stats = normalize(samples)
    z = np.clip((samples - stats["center"]) / stats["spread"], -6, 6)
    a = np.column_stack((z, np.ones(len(z), np.float64)))
    y = targets - samples[:, quality.D]
    ridge = np.eye(a.shape[1]) * 1e-4 * len(z)
    ridge[-1, -1] = 0
    weights = np.ones(len(y))
    for _ in range(10):
        weighted = a.T * weights
        coefficient = np.linalg.solve(weighted @ a + ridge, weighted @ y)
        error = a @ coefficient - y
        weights = 1 / np.sqrt(1 + (error / 0.05) ** 2)
    return Controls(
        **stats,
        affine=coefficient.astype(np.float32),
        median=np.asarray([np.median(y)], np.float32),
    )
