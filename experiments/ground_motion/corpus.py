"""Keep labels separate and match repeated appearances by physical trajectory."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rover_replay.records import digest
from wheel_localization import features as wheel, export
from visual_motion import fusion, online
from . import generate as G, inputs as I


@dataclass(frozen=True)
class Dataset:
    raw: dict
    truth: np.ndarray
    keys: dict
    identities: tuple
    photos: tuple
    conditions: tuple

    def view(self, mode):
        return I.prepare(self.raw, mode)


def load(root, parts, *, pilot=False):
    if not parts or len(parts) != len(set(parts)):
        raise ValueError("recording groups")
    cols = {}
    keys = {}
    ids = []
    photos = []
    conditions = []
    for name in parts:
        repo = G.repository(root, name, pilot=pilot)
        keys[name] = repo.inventory()[1]
        for row, x in repo.read():
            c = G.draw(repo.recipe["seed"], name, row["index"])
            if (
                c.kind != row["kind"]
                or c.condition != row["appearance"]
                or list(c.dropped) != row["gaps"]
                or sum(row["ground"].values()) != int((x["ground"][:, 0] == 0).sum())
            ):
                raise ValueError("mismatched exposure")
            for j in c.dropped:
                if any(
                    x[k][max(0, j - 1) : j + 1].any()
                    for k in ("ground", "images", "quality")
                ):
                    raise ValueError("bridged a missing measurement")
            ids.append(row["physics"])
            photos.append(row["views"])
            conditions.append(c.condition)
            for k, v in x.items():
                # Remove the unobserved encoders before producing model inputs.
                cols.setdefault(k, []).append(v[:, [0, 1, 8]] if k == "raw" else v)
    arrays = {k: np.stack(v) for k, v in cols.items()}
    labels = arrays.pop("truth")
    return Dataset(arrays, labels, keys, tuple(ids), tuple(photos), tuple(conditions))


def separate(*groups):
    seen = set()
    for group in groups:
        ids = set(group.identities)
        if seen.intersection(ids) or len(ids) != len(group.identities):
            raise ValueError("reused drive")
        seen.update(ids)


def same(a, b):
    if (
        a.identities != b.identities
        or not np.array_equal(a.truth, b.truth)
        or not np.array_equal(a.raw["raw"], b.raw["raw"])
    ):
        raise ValueError("different test drives")


def code():
    modules = (I, I.L, I.S, I.W, I.P, I.E, wheel, export, online, fusion)
    return {
        **{m.__name__: digest(Path(m.__file__).read_bytes()) for m in modules},
        "corpus": digest(Path(__file__).read_bytes()),
    }
