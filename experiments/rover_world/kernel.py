"""Small-data control. Predict a final displacement from the plan as a whole."""

from dataclasses import dataclass

import numpy as np

from .context import Context, reflected


def _matern(left, right):
    distance = np.linalg.norm(left[:, None] - right[None], axis=-1)
    r = (np.sqrt(3) / 1.5) * distance
    return (1 + r) * np.exp(-r)


def _basis(context, q):
    summary = np.column_stack((q.initial, q.commands.mean(1))) / context.nominal.scale
    prior = 0.5 * (
        context.nominal.predict(q)[:, -1] + context.bounded.predict(q)[:, -1]
    )
    return summary, prior


@dataclass(frozen=True)
class Kernel:
    """Matérn-3/2 kernel ridge regression with mirrored training examples.

    This baseline produces an endpoint only. The summary includes *all* actions
    in the query. It is not an intermediate-step predictor.
    """

    context: Context
    inputs: np.ndarray
    weights: np.ndarray

    @classmethod
    def fit(cls, context, data):
        if context.name != data.name:
            raise ValueError("wrong calibration")
        x, base = _basis(context, data.query)
        y, flip = _basis(context, reflected(data.query))
        z = np.vstack((x, y))
        labels = np.vstack([data.target - base, data.target * [1, -1, -1] - flip])
        gram = _matern(z, z) + np.eye(len(z)) * 0.05
        weights = np.linalg.solve(gram, labels)
        return cls(context, z, weights)

    def predict(self, query):
        z, base = _basis(self.context, query)
        return base + np.einsum("ij,jk->ik", _matern(z, self.inputs), self.weights)
