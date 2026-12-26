"""Optional single-thread implementation of the missing-region appearance filter."""

import numpy as np

from ...filter import Estimate
from .. import bank, mixture


class Native:
    """Keep original BLAS, exp and tanh. Fuse the fixed-size row operations."""

    def __init__(self, model):
        import _completion_cpu

        if (
            model.kind != "adaptive"
            or bank.N != 12
            or len(bank.COLUMNS) != 44
            or mixture.OUTPUTS != 14
            or mixture.WIDTH != 32
        ):
            raise ValueError("unexpected completion model")
        self.params = model.values
        self.cpu = _completion_cpu

    def predict(self, rows):
        p = self.params
        x = self.cpu.normalize(rows, p["center"], p["spread"])
        for index in (1, 2, 3):
            x = x @ p[f"w{index}"]
            x += p[f"b{index}"]
            if index != 3:
                np.maximum(x, 0, out=x)
        logits = self.cpu.shifted(rows, x)
        np.exp(logits, out=logits)
        mean = self.cpu.blend(rows, logits, 12 * np.tanh(x[:, bank.N]))
        scale = np.exp(np.clip(2.5 + x[:, bank.N + 1], -0.7, 4.3))
        return Estimate(mean, scale)
