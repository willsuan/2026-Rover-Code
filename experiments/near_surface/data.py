"""Read matched observation archives and enforce the color-only ablation."""

from __future__ import annotations
from dataclasses import asdict, dataclass
import numpy as np
from low_obstacles.data import separate
from . import archive as A, model


@dataclass(frozen=True)
class Dataset:
    keys: dict
    scenes: tuple
    signals: tuple
    rows: tuple
    arrays: dict

    def labels(self):
        return (
            self.arrays["coverage"][self.arrays["valid"].astype(bool)].astype(
                np.float32
            )
            / 16.0
        )


@dataclass(frozen=True)
class Learning:
    data: Dataset
    variant: str

    def learning(self):
        x = self.data.arrays
        valid = x["valid"].astype(bool)
        if not valid.any():
            raise ValueError("no registered scenes")
        return model.features(x["inputs"][valid], self.variant), self.data.labels()


def load(root, parts, pilot):
    if (
        not parts
        or len(set(parts)) != len(parts)
        or len(parts) > 1
        and not set(parts).issubset(A.FIT)
    ):
        raise ValueError("incompatible cohorts")
    total = sum(A.count(k, pilot) for k in parts)
    keys = {}
    scenes = []
    rows = []
    buffers = {}
    for name in parts:
        store = A.repository(root, name, pilot)
        keys[name] = store.inventory()[1]
        for j, (row, x) in enumerate(store.read()):
            item, case, lengths = A.fixture(name, j, pilot)
            if (
                row["scene"] != asdict(item)
                or row["layout"] != case
                or row["frames"] != list(lengths)
                or [not k for k in row["issues"]] != x["valid"].astype(bool).tolist()
            ):
                raise ValueError("different observation")
            if not buffers:
                buffers = {
                    k: np.empty((total, *v.shape), v.dtype) for k, v in x.items()
                }
            for k, v in x.items():
                buffers[k][len(rows)] = v
            scenes.append(item)
            rows.append(row)
    if len(rows) != total:
        raise ValueError("incomplete group")
    d = Dataset(
        keys, tuple(scenes), tuple(r["original"] for r in rows), tuple(rows), buffers
    )
    separate(d)
    return d


def paired(left, right):
    if (
        set(left.keys) != {"small"}
        or set(right.keys) != {"pattern"}
        or left.scenes != right.scenes
        or left.signals != right.signals
        or any(
            a["depth"] != b["depth"] or a["color"] == b["color"]
            for a, b in zip(left.rows, right.rows, strict=True)
        )
    ):
        raise ValueError("unpaired scenes")
    x, y = left.arrays, right.arrays
    if any(
        not np.array_equal(x[k], y[k]) for k in x if k != "inputs"
    ) or not np.array_equal(x["inputs"][:, :, :, :6], y["inputs"][:, :, :, :6]):
        raise ValueError("color changed range or evaluation")
