"""Use the moving stereo observer's first frame to choose the departure contour."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

from camera_tracking import archive, simulate as sim
from corridor_study import choice
from hazard_map import analytic
from rover_replay.records import digest
from single_survey import drive as original, model as prior_model, select as prior
from study_io import blocks, driving
from visual_motion import render, scene

from . import measure, model, select


ARMS = ("single", "tuned", "frozen", *measure.ARMS)
PARTS = original.PARTS
SHAPE = (2, *measure.S.SHAPE)


def parked(c, opt):
    """Reproduce the exact first tick of the camera tracker. No depth oracle."""
    rig = sim.Inspector(c.ground, sim.Motor(**c.motor))
    for _ in range(sim.HISTORY):
        state = sim.Rig.tick(rig, 0.0, 0.0)
    origin = state.pose + c.poses[0]
    if 0 in opt.lost:
        return origin, np.zeros(SHAPE, "u1")
    images = render.Renderer(opt.seed, opt.exposure).capture(rig, 0)
    if images.camera != measure.CAM:
        raise ValueError("different simulated mount")
    return origin, np.stack([images.left, images.right])


@dataclass(frozen=True)
class Survey:
    pilot: bool
    key: str
    prior_key: str
    selected: str
    rule: dict
    frozen: prior_model.Model
    models: dict[str, model.Model]

    @classmethod
    def open(cls, folder, previous, pilot):
        doc, models, key = select.load(folder, pilot)
        old, refs, old_key = prior.load(previous, pilot)
        return cls(
            pilot,
            key,
            old_key,
            doc["selected"],
            doc["geometry"]["rule"],
            refs[old["selected"]],
            models,
        )

    def contour(self, arm, frame):
        p = frame.patch
        if arm == "single":
            return analytic.original(p.preview.field[None])[0]
        if arm == "tuned":
            return analytic.apply(p.channels[None].astype("f2"), self.rule)[0][0]
        if arm == "frozen":
            return self.frozen.predict(p).raised
        if arm not in self.models:
            raise ValueError("stereo drive condition")
        return self.models[arm].predict(frame).raised

    def plan(self, arm, route, origin, pair, settings):
        frame = measure.read(pair)
        raised = self.contour(arm, frame)
        preview = frame.patch.preview
        plan = choice.resolve(
            "detour", route, origin, preview, settings, contour=raised
        )
        # Reconstruct the disparity separately as archived evidence. Exclude
        # this additional matching pass from the independent latency study.
        return plan, dict(
            pair=pair,
            disparity=measure.disparity(pair),
            origin=origin,
            support=preview.field[1] >= 0.30,
            raised=raised,
        )


def validate(raw, n):
    if raw["pair"].shape != (n, 1, *SHAPE) or raw["pair"].dtype != np.uint8:
        raise ValueError("recorded camera pair")
    original.validate({k: v for k, v in raw.items() if k != "pair"}, n)


def store(root, part, arm, survey, native):
    if part not in PARTS or arm not in ARMS:
        raise ValueError("stereo drive")
    doc = archive.spec(part, original.METHOD, None, pilot=survey.pilot, native=native)
    doc.update(
        format="stereo-height-drive-1",
        seed=826637 if survey.pilot else 826619,
        arm=arm,
        selection=survey.key,
        prior=survey.prior_key,
        experiment=digest(Path(__file__).read_bytes()),
    )
    return blocks.Archive(root / arm / part, doc, validate)


def produce(recipe, bank, survey, index):
    c, opt = sim.course(recipe["seed"], recipe["part"], index)
    origin, pair = parked(c, opt)
    plan, data = survey.plan(recipe["arm"], c.route, origin, pair, bank.settings)
    start = sim.departure.Start(plan, pair, origin)
    err = sim.noise(recipe["seed"], index)
    sample = sim.drive(c, opt, start, err, original.METHOD)
    row, raw = driving.collect(c, index, (original.METHOD,), lambda k: sample.run)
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
    for name in ("folder", "previous", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("arms", choices=ARMS, nargs="+")
    p.add_argument("--parts", choices=PARTS, nargs="+", default=PARTS)
    for flag in ("pilot", "portable", "verify"):
        p.add_argument("--" + flag, action="store_true")
    a = p.parse_args()
    if len(set(a.arms)) != len(a.arms) or len(set(a.parts)) != len(a.parts):
        p.error("repeat with --verify")
    survey = Survey.open(a.folder, a.previous, a.pilot)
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
