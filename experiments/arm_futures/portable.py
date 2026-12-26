"""NumPy-only replay of the 486-coefficient release scorer.

This frozen readout consumes preprocessed synthetic observations. It cannot
validate a camera, authorize a move, choose a grasp or create a release.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import numpy as np

SOURCE = "5dd40d43ba3c9eefb172b99b8e8c720cd1b31d7054a9e8c1de02e7f81f9a91c7"
SIGNATURE = "0fb485f93cc2a2dbe67ee06171c18405f9788375445ee5d83c9ec660fc9d1ba3"
SHAPES = {
    "context.0.bias": (12,),
    "context.0.weight": (12, 33),
    "delta.bias": (2,),
    "delta.weight": (2, 12),
    "events.bias": (4,),
    "events.weight": (4, 12),
}


def pack(source):
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE:
        raise ValueError("use the issued synthetic comparison weights")
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        flat = b"".join(
            archive["distilled-0." + k].astype("<f4").tobytes() for k in SHAPES
        )
    if hashlib.sha256(flat).hexdigest() != SIGNATURE:
        raise ValueError("different distilled parameters")
    return flat


@dataclass(frozen=True)
class Ranking:
    selected: int
    scores: np.ndarray
    terminal_mm: np.ndarray
    probabilities: np.ndarray
    drift_mm: np.ndarray


class Reader:
    def __init__(self, weights):
        if len(weights) != 1944 or hashlib.sha256(weights).hexdigest() != SIGNATURE:
            raise ValueError("different release scorer")
        params = []
        start = 0
        for shape in SHAPES.values():
            n = int(np.prod(shape))
            params.append(
                np.frombuffer(weights, dtype="<f4", count=n, offset=start).reshape(
                    shape
                )
            )
            start += n * 4
        self.weights = tuple(params)

    def rank(self, state, history, actions_mm, goal_mm):
        """Rank the known, ordered options, or return no selection for an empty set."""
        n = len(actions_mm)
        if n > 6:
            raise ValueError("too many templates")
        for x, shape in (
            (state, (22,)),
            (history, (12, 6)),
            (actions_mm, (n, 4)),
            (goal_mm, (2,)),
        ):
            if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError("invalid release evidence")
        if (
            (np.abs(state) > 5).any()
            or (np.abs(history) > 5).any()
            or np.linalg.norm(goal_mm) > 12.0001
            or (np.linalg.norm(actions_mm[:, :2], axis=1) > 20.001).any()
            or (np.abs(actions_mm[:, 2:]) > 85).any()
        ):
            raise ValueError("outside replay domain")
        if not n:
            return None
        first, w, c, u, d, v = self.weights
        shared = np.concatenate((state, history.mean(0), np.ones(1, np.float32)))
        x = np.concatenate(
            (np.broadcast_to(shared, (n, len(shared))), actions_mm / 12), 1
        )
        hidden = x @ w.T + first
        hidden = hidden / (1 + np.exp(-hidden))
        terminal = hidden @ u.T + c + x[:, -2:]
        e = hidden @ v.T + d
        value = -np.square(terminal - goal_mm / 12).sum(1) / (
            2 * (5 / 12) ** 2
        ) - np.logaddexp(0.0, -e[:, 0])
        return Ranking(
            int(value.argmax()),
            value,
            terminal * 12,
            1 / (1 + np.exp(-e[:, :3])),
            np.maximum(e[:, 3], 0) * 5,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    data = pack(Path(__file__).with_name("weights") / "policies.npz")
    if not a.verify:
        with a.output.open("xb") as f:
            f.write(data)
    Reader(a.output.read_bytes())
    print(len(data), SIGNATURE)


if __name__ == "__main__":
    main()
