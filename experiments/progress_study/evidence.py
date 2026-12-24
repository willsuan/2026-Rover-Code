"""Evidence available at a tracking decision, with no physics dependencies."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

INTERVAL_MS = 200
PERIOD_MS = 20
TICKS = np.arange(0, 360, 10)
TIMES = TICKS * PERIOD_MS
END_EARLY = 5800


@dataclass(frozen=True)
class Inputs:
    measured: np.ndarray  # [N,T,3] independent pose measurements
    target: np.ndarray  # reference through current tick
    requests: np.ndarray  # [N,T,2,2] previous two 100 ms side commands
    goal: np.ndarray  # goal scheduled before the drive

    def check(self):
        n, t, d = self.measured.shape
        if (
            not n
            or not 1 <= t <= len(TIMES)
            or d != 3
            or self.goal.shape != (n, 3)
            or self.target.shape != self.measured.shape
            or self.requests.shape != (n, t, 2, 2)
            or self.requests[:, 0].any()
            or np.max(abs(self.requests)) > 0.950001
            or not all(
                x.dtype.kind == "f" and np.isfinite(x).all() and np.max(abs(x)) < 50.0
                for x in vars(self).values()
            )
        ):
            raise ValueError("progress observations")

    def take(self, i):
        return Inputs(*(x[i] for x in vars(self).values()))

    def until(self, n):
        if type(n) is not int or not 1 <= n <= self.measured.shape[1]:
            raise ValueError("progress prefix")
        return Inputs(
            self.measured[:, :n], self.target[:, :n], self.requests[:, :n], self.goal
        )


def observe(measured, reference, commands):
    # At t=0 no commands have been sent. At all later opportunities use
    # exactly the two most recent completed 100 ms request blocks.
    n = len(measured)
    if reference.shape != (n, 411, 3) or commands.shape != (n, 410, 2):
        raise ValueError("archived trace size")
    ticks = np.zeros((n, len(TICKS), 2, 2))
    ticks[:, 1:] = commands[:, : TICKS[-1] : 5].reshape(n, len(TICKS) - 1, 2, 2)
    x = Inputs(
        measured.astype(float),
        reference[:, TICKS].astype(float),
        ticks,
        reference[:, -1].astype(float),
    )
    x.check()
    return x
