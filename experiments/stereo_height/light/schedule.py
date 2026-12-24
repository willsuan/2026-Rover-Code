"""Balance the number of exposures and the model-selection criterion across arms."""

from __future__ import annotations

import numpy as np
from hazard_map import predict
from rover_replay.records import finite
from single_survey import model as survey


ARMS = dict(
    mixed_depth="depth", mixed="agreement", paired="agreement", consistent="agreement"
)
EPOCHS = survey.EPOCHS
BATCH = survey.BATCH
SEED = survey.SEED
PENALTY = 0.5


def draws(n, arm, epochs=EPOCHS):
    """Yield a two-column (view, layout) array for each update, grouped by epoch."""
    if arm not in ARMS or n < BATCH or n % BATCH or epochs < 2 or epochs % 2:
        raise ValueError("balanced lighting schedule")
    rng = np.random.default_rng(SEED)
    for _ in range(epochs // 2):
        if arm in ("paired", "consistent"):
            ids = rng.permutation(n).reshape(-1, BATCH // 2)
            observations = np.tile(ids, (1, 2))
            right = np.broadcast_to(np.arange(BATCH) >= BATCH // 2, observations.shape)
            pair = np.stack([right, observations], axis=2)
            yield from np.split(pair, 2)
        else:
            original = rng.integers(0, 2, size=n)
            for phase in (0, 1):
                ids = rng.permutation(n)
                yield np.stack([original[ids] ^ phase, ids], axis=1).reshape(
                    -1, BATCH, 2
                )


def select(grid):
    if [a["threshold"] for a in grid] != list(predict.GRID):
        raise ValueError("lighting threshold grid")
    for row in grid:
        if type(row["threshold"]) is not int or any(
            not finite(row[k]) or not 0 <= row[k] <= 1 for k in ("lit", "plain")
        ):
            raise ValueError("lighting development score")

    def criterion(r):
        return min(r["lit"], r["plain"])

    winner = max(grid, key=lambda r: (criterion(r), r["threshold"]))
    return dict(**winner, iou=criterion(winner))


def validate(doc, arm, pilot):
    if (
        doc["treatment"] != arm
        or doc["arm"] != ARMS[arm]
        or doc["context"]["pilot"] is not pilot
        or doc["recipe"]["epochs"] != (2 if pilot else EPOCHS)
        or doc["consistency"] != (PENALTY if arm == "consistent" else 0.0)
    ):
        raise ValueError("lighting training record")
    for r in doc["history"]:
        if any(r[k] != v for k, v in select(r["grid"]).items()):
            raise ValueError("lighting group score")
    return survey.selection(doc)


def score(outputs, dev):
    groups = {}
    errors = []
    for name, out, d in zip(("lit", "plain"), outputs, dev, strict=True):
        v = predict.decode(out, d.observed, 50)
        y = d.height >= predict.LIMIT
        if not y.any():
            raise ValueError("empty lighting development labels")
        groups[name] = []
        for cut in predict.GRID:
            z = v.risk >= cut / 100.0
            groups[name].append(float((z & y).sum() / (z | y).sum()))
        errors.append(float(np.mean(abs(v.height - d.height), dtype=float)))
    grid = [
        dict(threshold=cut, lit=a, plain=b)
        for cut, a, b in zip(predict.GRID, groups["lit"], groups["plain"], strict=True)
    ]
    return dict(grid=grid, mae_m=sum(errors) / 2, **select(grid))
