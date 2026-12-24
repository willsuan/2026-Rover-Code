"""Predict from one measured stereo pair using small numeric weights."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path

import cv2
import numpy as np
from hazard_map import predict
from rover_replay.records import canonical, digest, parse
from single_survey import model as survey

from . import measure


def schema(arm):
    return dict(
        format="stereo-height-1",
        scope="synthetic",
        kind="context",
        arm=arm,
        channels=measure.channels(arm),
        target_m=predict.LIMIT,
        inference=digest(Path(__file__).read_bytes()),
        network_math=digest(Path(predict.__file__).read_bytes()),
    )


def context():
    return dict(
        survey.inputs(),
        format="stereo-sweep-1",
        costs=list(measure.COSTS),
        opencv=cv2.__version__,
        measurement=digest(Path(measure.__file__).read_bytes()),
        matcher=digest(Path(measure.matcher.__file__).read_bytes()),
    )


@dataclass(frozen=True)
class Model:
    # A plain height model would accept a depth-only Patch. Require all six
    # photometric channels at this boundary even for the matched controls.
    net: predict.Model

    @classmethod
    def load(cls, folder, arm):
        raw = (folder / "model.json").read_bytes()
        doc = parse(raw)
        blob = (folder / "weights.npz").read_bytes()
        if (
            canonical(doc) + b"\n" != raw
            or doc["weights"] != digest(blob)
            or any(doc[k] != v for k, v in schema(arm).items())
            or any(doc["context"][k] != v for k, v in context().items())
        ):
            raise ValueError("stereo height checkpoint")
        best = survey.selection(doc)
        if (
            type(doc["threshold"]) is not int
            or doc["threshold"] != best["threshold"]
            or type(doc["epoch"]) is not int
            or doc["epoch"] != best["epoch"]
        ):
            raise ValueError("stereo development selection")
        with np.load(io.BytesIO(blob), allow_pickle=False) as z:
            if len(z.files) != len(set(z.files)):
                raise ValueError("duplicate stereo weight")
            params = dict(z)
        predict.validate(doc["kind"], params)
        for a in params.values():
            a.flags.writeable = False
        return cls(
            predict.Model(params, doc["kind"], doc["threshold"], digest(raw), doc)
        )

    def batch(self, layers, agreement, observed):
        x = measure.inputs(layers, agreement, self.net.meta["arm"])
        return self.net.batch(x, observed)

    def predict(self, frame):
        p = frame.patch
        ready = p.preview.plane is not None and not p.preview.reason
        out = self.batch(p.channels[None], frame.agreement[None], np.array([ready]))
        return predict.Maps(out.risk[0], out.height[0], out.raised[0])

    def image(self, pair):
        return self.predict(measure.read(pair))
