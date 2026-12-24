"""Change the parked contour only. Re-render motion and integrate the plant."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from camera_tracking import archive, simulate as sim
from corridor_study import choice
from hazard_map import analytic, features
from rover_replay.records import digest
from study_io import blocks, driving
from terrain_forecast import sensor
from visual_motion import scene

from . import model, project, select

PARTS = ("test", "combined", "changed")
ARMS = ("single", "tuned", "learned")
METHOD = "identified"
EXTRA = {
    "disparity": ("u2", sensor.SHAPE),
    "origin": ("f8", (3,)),
    "support": ("?", features.PLAN),
    "raised": ("?", features.PLAN),
}


@dataclass(frozen=True)
class Survey:
    key: str
    rule: dict
    network: model.Model
    pilot: bool

    @classmethod
    def open(cls, folder, pilot):
        doc, models, key = select.load(folder, pilot)
        return cls(key, doc["geometry"]["rule"], models[doc["selected"]], pilot)

    def contour(self, arm, patch):
        if arm == "single":
            return analytic.original(patch.preview.field[None])[0]
        if arm == "tuned":
            # Apply the same rounding as the development cache.
            return analytic.apply(patch.channels[None].astype("f2"), self.rule)[0][0]
        if arm == "learned":
            return self.network.predict(patch).raised
        raise ValueError("unknown survey arm")

    def plan(self, arm, route, origin, image, settings):
        patch = project.patch(image)
        raised = self.contour(arm, patch)
        plan = choice.resolve(
            "detour", route, origin, patch.preview, settings, contour=raised
        )
        data = dict(
            disparity=image,
            origin=origin,
            support=patch.preview.field[1] >= 0.30,
            raised=raised,
        )
        return plan, data


def validate(raw, n):
    for k, (dtype, shape) in EXTRA.items():
        if (
            raw[k].dtype != np.dtype(dtype)
            or raw[k].shape != (n, 1, *shape)
            or not np.isfinite(raw[k]).all()
        ):
            raise ValueError("departure data " + k)
    archive.validate({k: v for k, v in raw.items() if k not in EXTRA}, n)


def store(root, part, arm, survey, native):
    if part not in PARTS or arm not in ARMS:
        raise ValueError("single-image course")
    doc = archive.spec(part, METHOD, None, pilot=survey.pilot, native=native)
    doc.update(
        format="survey-drive-1",
        seed=773537 if survey.pilot else 773513,
        arm=arm,
        selection=survey.key,
        experiment=digest(Path(__file__).read_bytes()),
    )
    return blocks.Archive(root / arm / part, doc, validate)


def produce(recipe, bank, survey, index):
    c, opt, start, err = sim.scenario(recipe["seed"], recipe["part"], index, bank)
    plan, data = survey.plan(
        recipe["arm"], c.route, start.pose, start.image, bank.settings
    )
    sample = sim.drive(c, opt, replace(start, proposal=plan), err, METHOD)
    row, raw = driving.collect(c, index, (METHOD,), lambda k: sample.run)
    row.update(
        views=sample.views,
        lost=list(opt.lost),
        optics=asdict(opt.exposure),
        perturbations=scene.identify(err),
    )
    raw.update({k: x[None] for k, x in {**sample.evidence, **data}.items()})
    return row, raw


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("arms", choices=ARMS, nargs="+")
    p.add_argument("--parts", choices=PARTS, nargs="+", default=PARTS)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--portable", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if len(set(a.arms)) != len(a.arms) or len(set(a.parts)) != len(a.parts):
        p.error("repeat with --verify")
    survey = Survey.open(a.models, a.pilot)
    bank = sim.setup(not a.portable)
    for arm in a.arms:
        for part in a.parts:
            repo = store(a.out, part, arm, survey, not a.portable)
            key = repo.publish(
                lambda i: produce(repo.recipe, bank, survey, i),
                verify=a.verify,
                progress=lambda n, t: print(
                    arm, part, n, repo.recipe["groups"], round(t, 2), flush=True
                ),
            )
            print(arm, part, key, flush=True)


if __name__ == "__main__":
    main()
