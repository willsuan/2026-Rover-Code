"""Single-exposure contour inference. Only numeric weights enter the runtime."""

from __future__ import annotations
import io
from pathlib import Path
import numpy as np
from hazard_map import features, predict
from rover_replay.records import canonical, digest, finite, natural, parse

from . import project

VERSION = "one-depth-1"
SEED = 394351
BATCH = 32
EPOCHS = 20


def inputs():
    return dict(
        projection=digest(Path(project.__file__).read_bytes()),
        features=digest(Path(features.__file__).read_bytes()),
        channels=list(project.CHANNELS),
    )


def format_for(arm):
    return dict(
        format=VERSION,
        scope="synthetic",
        arm=arm,
        kind=project.KINDS[arm],
        target_m=predict.LIMIT,
        inference=digest(Path(__file__).read_bytes()),
        network_math=digest(Path(predict.__file__).read_bytes()),
    )


def selection(doc):
    """Recompute the selection from the complete logged trajectory."""
    recipe = doc["recipe"]
    if recipe != {"epochs": len(doc["history"]), "seed": SEED, "batch_size": BATCH}:
        raise ValueError("survey training recipe")
    natural(recipe["epochs"], 1, EPOCHS)
    for i, row in enumerate(doc["history"], 1):
        if (
            row["epoch"] != i
            or type(row["threshold"]) is not int
            or row["threshold"] not in predict.GRID
            or not finite(row["iou"], row["mae_m"], row["objective"])
            or not 0 <= row["iou"] <= 1
            or row["mae_m"] < 0
        ):
            raise ValueError("survey training history")
    return max(doc["history"], key=lambda row: row["iou"])


class Model(predict.Model):
    @classmethod
    def load(cls, folder, arm=None):
        folder = Path(folder)
        note = (folder / "model.json").read_bytes()
        doc = parse(note)
        blob = (folder / "weights.npz").read_bytes()
        name = doc["arm"]
        if (
            canonical(doc) + b"\n" != note
            or name not in project.KINDS
            or (arm is not None and arm != name)
            or doc["weights"] != digest(blob)
            or any(doc[k] != v for k, v in format_for(name).items())
            or any(doc["context"][k] != v for k, v in inputs().items())
        ):
            raise ValueError("wrong single-exposure model")
        best = selection(doc)
        if (
            type(doc["threshold"]) is not int
            or doc["threshold"] != best["threshold"]
            or doc["epoch"] != best["epoch"]
        ):
            raise ValueError("wrong development selection")
        with np.load(io.BytesIO(blob), allow_pickle=False) as z:
            if len(z.files) != len(set(z.files)):
                raise ValueError("duplicate single-exposure weight")
            params = dict(z)
        predict.validate(doc["kind"], params)
        for v in params.values():
            v.flags.writeable = False
        return cls(params, doc["kind"], doc["threshold"], digest(note), doc)

    def batch(self, layers, observed):
        return super().batch(project.ablate(layers, self.meta["arm"]), observed)

    def image(self, disparity):
        return self.predict(project.patch(disparity))
