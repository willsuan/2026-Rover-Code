"""Inspect one saved stereo pair without loading a simulator or connecting devices."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from corridor_study.paths import Route
from rover_replay.records import canonical, digest, seal
from stereo_height import measure, select, model as stereo

from . import model, planner


@dataclass(frozen=True)
class CameraReview:
    network: stereo.Model
    residuals: model.Residuals
    key: str

    @classmethod
    def open(cls, height, residuals):
        _, networks, key = select.load(Path(height))
        heads, fitted = model.Residuals.load(residuals, key)
        return cls(networks["agreement"], heads, fitted)

    def choose(self, route, measured, pair):
        if (
            not isinstance(route, Route)
            or not isinstance(measured, np.ndarray)
            or measured.shape != (3,)
            or not np.isfinite(measured).all()
        ):
            raise ValueError("requested route or measured pose")
        frame = measure.read(pair)
        return planner.select(
            route,
            measured,
            frame.patch.preview,
            self.network.predict(frame),
            self.residuals,
        )


def read(path):
    with np.load(path, allow_pickle=False) as arrays:
        if sorted(arrays.files) != ["measured", "pair", "route"]:
            raise ValueError("expected pair, route and measured only")
        parameters = arrays["route"]
        if parameters.shape != (3,):
            raise ValueError("expected length, offset and bow")
        return Route(*map(float, parameters)), arrays["measured"], arrays["pair"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("height", "residuals", "input", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    bank = CameraReview.open(a.height, a.residuals)
    view = bank.choose(*read(a.input))
    plan = view.proposal
    data = (
        canonical(
            dict(
                format="swept-camera-review-1",
                scope="synthetic",
                checkpoint=bank.key,
                input=digest(a.input.read_bytes()),
                declined=plan.held,
                reason=plan.reason,
                offsets_m=plan.knots,
                inferred_boxes_m=view.boxes.tolist(),
                sampled_gap_m=plan.chosen_gap,
                sampling_allowance_m=view.sampling,
                coverage=plan.support,
            )
        )
        + b"\n"
    )
    if a.verify:
        if a.out.read_bytes() != data:
            raise ValueError("different camera review")
    else:
        seal(a.out, data)
    print(digest(data))


if __name__ == "__main__":
    main()
