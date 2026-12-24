"""Separate available measurements, intended actions and forecast labels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from .episodes import BLOCK, END, HISTORY, TICKS, inventory, load_chunk

DT = 0.10
PAST = HISTORY // BLOCK
FUTURE = (END - HISTORY) // BLOCK
TAIL = (TICKS - END) // BLOCK
RADIUS = 0.14
TRACK = 0.93


def check(name, x, shape, bound):
    if (
        not isinstance(x, np.ndarray)
        or x.dtype.kind != "f"
        or x.shape != shape
        or not np.isfinite(x).all()
        or np.max(np.abs(x)) > bound
    ):
        raise ValueError(f"invalid {name}")


@dataclass(frozen=True)
class History:
    actions: np.ndarray  # [B,20,2] m/s, held for 100 ms
    encoder: np.ndarray  # [B,20,6] signed rad/s at block end
    gyro: np.ndarray  # [B,20] independent yaw rate rad/s at block end

    def validate(self):
        n = len(self.actions)
        if not n:
            raise ValueError("empty history")
        check("past actions", self.actions, (n, PAST, 2), 1.200001)
        check("encoder rates", self.encoder, (n, PAST, 6), 20.0)
        check("yaw rates", self.gyro, (n, PAST), 8.0)

    def take(self, index):
        return History(self.actions[index], self.encoder[index], self.gyro[index])

    def mirrored(self):
        return History(
            self.actions[..., ::-1], self.encoder[..., [3, 4, 5, 0, 1, 2]], -self.gyro
        )


@dataclass(frozen=True)
class Query:
    history: History
    plan: np.ndarray  # [B,K,2], K <= 30

    def validate(self):
        self.history.validate()
        if self.plan.ndim != 3 or not 1 <= self.plan.shape[1] <= FUTURE + TAIL:
            raise ValueError("forecast horizon")
        check(
            "future actions",
            self.plan,
            (len(self.history.actions), self.plan.shape[1], 2),
            1.200001,
        )

    def take(self, index):
        return Query(self.history.take(index), self.plan[index])

    def mirrored(self):
        return Query(self.history.mirrored(), self.plan[..., ::-1])


@dataclass(frozen=True)
class Targets:
    path: np.ndarray  # translation and continuous heading in the start body frame
    velocity: np.ndarray  # end-of-block planar body twist
    encoder: np.ndarray
    # The following labels summarize each block, never a prediction input.
    tilt: np.ndarray
    low_load: np.ndarray
    contact: np.ndarray

    def take(self, index):
        return Targets(*(getattr(self, k)[index] for k in self.__annotations__))


@dataclass(frozen=True)
class Data:
    query: Query
    target: Targets
    manifest: str
    split: str

    def take(self, index):
        return Data(
            self.query.take(index), self.target.take(index), self.manifest, self.split
        )


def relative(path, origin):
    """Transform path [B,K,3] by inverse(origin [B,3]), preserving full turns."""
    x, y, theta = np.moveaxis(path - origin[:, None], -1, 0)
    c = np.cos(origin[:, 2:3])
    s = np.sin(origin[:, 2:3])
    return np.stack([c * x + s * y, c * y - s * x, theta], axis=-1)


def block_commands(x):
    n, t, d = x.shape
    if (
        d != 2
        or t % BLOCK
        or not np.all(x.reshape(n, -1, BLOCK, 2) == x[:, ::BLOCK, None])
    ):
        raise ValueError("requests must be held for 100 ms")
    return x[:, ::BLOCK].copy()


def observed(past_actions, past_encoder, past_gyro):
    """The first sample is at the end of tick one, not at initial time."""
    n = len(past_actions)
    check("command history", past_actions, (n, HISTORY, 2), 1.200001)
    check("encoder history", past_encoder, (n, HISTORY, 6), 20)
    check("gyro history", past_gyro, (n, HISTORY), 8)
    history = History(
        block_commands(past_actions),
        past_encoder[:, BLOCK - 1 :: BLOCK].copy(),
        past_gyro[:, BLOCK - 1 :: BLOCK].copy(),
    )
    history.validate()
    return history


def inputs(a: Mapping, *, tail=True):
    stop = None if tail else END
    history = observed(
        a["commands"][:, :HISTORY],
        a["rates"][:, 1 : HISTORY + 1],
        a["twist"][:, 1 : HISTORY + 1, 2],
    )
    q = Query(history, block_commands(a["commands"][:, HISTORY:stop]))
    q.validate()
    return q


def targets(a: Mapping):
    n = len(a["commands"])
    endpoints = slice(HISTORY + BLOCK, None, BLOCK)

    def blocks(v):
        return v[:, HISTORY + 1 :].reshape(n, -1, BLOCK)

    return Targets(
        relative(a["pose"][:, endpoints], a["pose"][:, HISTORY]),
        a["twist"][:, endpoints].copy(),
        a["rates"][:, endpoints].copy(),
        blocks(a["tilt"]).max(-1),
        (blocks(a["normal"].min(-1)) < 1).any(-1),
        blocks(a["belly"]).astype(bool).any(-1),
    )


def join(rows):
    if not rows:
        raise ValueError("missing observations")

    def cat(key):
        return np.concatenate([key(row) for row in rows])

    q = Query(
        History(
            *(
                cat(lambda row: getattr(row[0].history, k))
                for k in History.__annotations__
            )
        ),
        cat(lambda row: row[0].plan),
    )
    y = Targets(*(cat(lambda row: getattr(row[1], k)) for k in Targets.__annotations__))
    return q, y


def dataset(root, split, limit=None):
    """No unsealed partial corpus reads, even when a prefix is requested."""
    folder = Path(root) / split
    spec, entries, identity = inventory(folder, split)
    total = spec["episodes"] if limit is None else limit
    if type(total) is not int or not 1 <= total <= spec["episodes"]:
        raise ValueError("episode limit")
    groups = []
    for entry in entries:
        if entry["offset"] >= total:
            break
        batch = load_chunk(folder, entry)
        part = {k: v[: total - entry["offset"]] for k, v in batch.items()}
        groups.append((inputs(part), targets(part)))
    q, y = join(groups)
    return Data(q, y, identity, split)
