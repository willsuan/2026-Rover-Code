"""Record paired camera-controlled simulator runs. No live control interface."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from corridor_study import choice, paths
from rover_replay.records import digest
from study_io import blocks
from visual_motion import scene
from visual_motion.reacquire import drive as previous

from . import geometry, model, planner


MAIN = ("prior", "selected", "candidate")
EXTRA = ("agreement", "static", "tips")
SWEPT = ("candidate", "static", "tips")
PRIMARY = ("A", "B", "C", "D")
CONDITIONS = {
    "A": ("combined", 983077, 256),
    "B": ("combined", 983117, 256),
    "C": ("combined", 983147, 256),
    "D": ("combined", 983191, 256),
    "changed": ("changed", 983209, 128),
    "test": ("test", 983251, 128),
    "bands": ("bands", 983263, 64),
    "soft": ("soft", 983273, 64),
}
SMOKE = {"smoke": ("combined", 771941, 4), "blind": ("soft", 771961, 4)}


@dataclass(frozen=True)
class Setup:
    suite: previous.Setup
    settings: choice.Settings
    residuals: model.Residuals
    key: str

    @classmethod
    def open(cls, args):
        cv2.setNumThreads(1)
        cv2.setRNGSeed(30)
        suite = previous.Setup.open(args.height, args.survey, args.reader)
        weights, key = model.Residuals.load(args.residuals, suite.survey.key)
        return cls(suite, previous.S.setup(True).settings, weights, key)


def arguments(p):
    for name in ("height", "survey", "reader", "residuals", "out"):
        p.add_argument(name, type=Path)


def validate(raw, n, arms):
    for i in range(len(arms)):
        previous.validate({k: a[:, i : i + 1] for k, a in raw.items()}, n)
    if any(v.shape[1] != len(arms) for v in raw.values()):
        raise ValueError("different number of drives")
    for name in ("pair", "origin", "disparity", "support", "up"):
        x = raw[name]
        if not np.array_equal(x, np.broadcast_to(x[:, :1], x.shape)):
            raise ValueError("different parked evidence")


def store(root, block, setup):
    part, seed, count = {**CONDITIONS, **SMOKE}[block]
    arms = MAIN + EXTRA if block in ("A", "smoke") else MAIN
    base = previous.store(root, part, "selected", setup.suite).recipe
    files = [Path(m.__file__) for m in (geometry, model, planner)]
    files += [
        Path(__file__),
        *(
            Path(__file__).with_name(name)
            for name in ("sweep.cpp", "CMakeLists.txt", "PROTOCOL.md")
        ),
    ]
    spec = dict(
        base,
        format="swept-drives-1",
        block=block,
        stage=part,
        arm="paired",
        arms=list(arms),
        seed=seed,
        groups=count,
        residuals=setup.key,
        swept_settings=asdict(planner.CFG),
        procedure={f.name: digest(f.read_bytes()) for f in files},
    )
    return blocks.Archive(root / block, spec, lambda a, n: validate(a, n, arms))


def method(name, suite):
    return "prior" if name == "prior" else suite.reader.method


def survey(route, measured, pair, setup, arms):
    """Make all route decisions before beginning any rollout."""
    stereo = previous.stereo
    bank = setup.suite.survey
    frame = stereo.measure.read(pair)
    preview = frame.patch.preview
    depth = stereo.measure.disparity(pair)
    output = bank.models["agreement"].predict(frame)
    tuned = bank.contour(previous.RULE, frame)

    def plan(contour):
        return choice.resolve(
            "detour", route, measured, preview, setup.settings, contour=contour
        )

    original = plan(tuned)
    results = {}
    for name in arms:
        record = None
        if name in ("prior", "selected"):
            proposal, mask = original, tuned
        elif name == "agreement":
            mask = output.raised
            proposal = plan(mask)
        elif name in SWEPT:
            mask = output.risk >= model.THRESHOLD
            record = planner.select(
                route,
                measured,
                preview,
                output,
                setup.residuals,
                motion=name != "static",
                tips=name == "tips",
            )
            proposal = record.proposal
        else:
            raise ValueError("unknown policy")
        inputs = dict(
            pair=pair,
            origin=measured,
            disparity=depth,
            support=preview.field[1] >= 0.30,
            raised=mask,
        )
        results[name] = proposal, inputs, record
    return results


def describe(review):
    if review is None:
        return None
    return dict(
        boxes=review.boxes.tolist(),
        endpoint=None if review.endpoint is None else review.endpoint.tolist(),
        margins=None if review.breakdown is None else review.breakdown.tolist(),
        sampling=review.sampling,
        forecast=None if review.forecast is None else scene.identify([review.forecast]),
    )


def reference_key(command):
    """Sharing is allowed only for identical steering inputs within a road."""
    if command is None:
        return "declined"
    if isinstance(command, paths.Route):
        return "original"
    return scene.identify([command.poses, command.feedforward])


def produce(recipe, setup, index, *, reuse=True):
    seed = recipe["seed"]
    course, opt = previous.S.course(seed, recipe["part"], index)
    measured, pair = previous.stereo.parked(course, opt)
    plans = survey(course.route, measured, pair, setup, recipe["arms"])
    errors = previous.S.noise(seed, index)
    trials = {}
    records, arrays = {}, []
    for name, (plan, inputs, review) in plans.items():
        rule = method(name, setup.suite)
        key = (rule, reference_key(plan.command), plan.reason)
        if not reuse or key not in trials:
            start = previous.S.departure.Start(plan, pair, measured)
            trials[key] = previous.drive(
                course, opt, start, errors, rule, 0, setup.suite.reader
            )
        result, event = trials[key]
        # Same route may have been chosen with different estimated margins.
        run = replace(result.run, proposal=plan)
        row, raw = previous.driving.collect(
            course, index, (previous.METHOD,), lambda _name: run
        )
        row.update(
            views=result.views,
            lost=list(opt.lost),
            optics=asdict(opt.exposure),
            perturbations=scene.identify(errors),
            event=event,
            sweep=describe(review),
        )
        raw.update({k: v[None] for k, v in {**result.evidence, **inputs}.items()})
        records[name] = row
        arrays.append(raw)
    return dict(index=index, cases=records), {
        k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("blocks", nargs="+", choices=(*CONDITIONS, *SMOKE))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    setup = Setup.open(a)
    for name in a.blocks:
        repo = store(a.out, name, setup)
        # Verification deliberately computes each policy independently,
        # including all identical-reference pairs.
        key = repo.publish(
            lambda i: produce(repo.recipe, setup, i, reuse=not a.verify),
            verify=a.verify,
            progress=lambda n, t: print(
                name, n, repo.recipe["groups"], round(t, 2), flush=True
            ),
        )
        print(name, key, flush=True)


if __name__ == "__main__":
    main()
