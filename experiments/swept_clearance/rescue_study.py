"""Screen every request, then drive every distinct option on each frozen refusal."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from rover_replay.records import digest
from study_io import blocks
from visual_motion import scene

from . import drive, gate, gate_fit, rescue


BLOCKS = {"E": (983341, 256), "F": (983359, 256)}
PILOT = {"pilot": (983191, 12)}
POLICIES = ("swept", "earlier_if_available", "fallback", "strict", "search")
SOURCES = ("candidate", "selected", "rescue")


@dataclass(frozen=True)
class Study:
    setup: drive.Setup
    weights: gate.Weights
    key: str

    @classmethod
    def open(cls, args):
        setup = drive.Setup.open(args)
        weights, key = gate_fit.load(args.gate, setup, False)
        return cls(setup, weights, key)


def arguments(p):
    drive.arguments(p)
    p.add_argument("gate", type=Path)
    p.add_argument(
        "--pilot", action="store_true", help="small pipeline check on existing D roads"
    )


def validate(arrays, n):
    if set(arrays) != {"pair", "origin"}:
        raise ValueError("unexpected preflight fields")
    for k, shape, dtype in (
        ("pair", (n, *drive.previous.stereo.SHAPE), "u1"),
        ("origin", (n, 3), "f8"),
    ):
        a = arrays[k]
        if a.shape != shape or a.dtype != np.dtype(dtype) or not np.isfinite(a).all():
            raise ValueError("invalid parked observations")


def survey_store(study, root, name):
    seed, n = (PILOT | BLOCKS)[name]
    base = drive.store(root, "B", study.setup).recipe
    folder = Path(__file__).parent
    files = (
        "rescue.py",
        "rescue_study.py",
        "RESCUE_PROTOCOL.md",
        "gate.py",
        "gate_fit.py",
    )
    recipe = dict(
        base,
        format="swept-rescue-screen-1",
        block=name,
        arm="screen",
        arms=list(POLICIES),
        seed=seed,
        groups=n,
        gate=study.key,
        followup={k: digest((folder / k).read_bytes()) for k in files},
    )
    return blocks.Archive(root / f"rescue-{name}" / "survey", recipe, validate)


def assign(selected, decision):
    if decision.reason == "unchanged":
        return {}
    prior = "candidate" if selected.held else "selected"
    fallback = "selected" if decision.reason == "fallback" else "candidate"
    if fallback == "selected" and selected.held:
        raise ValueError("fallback requires an earlier departure")
    new = "rescue" if decision.review is not None else fallback
    return dict(
        swept="candidate",
        earlier_if_available=prior,
        fallback=fallback,
        strict=new if decision.strict else fallback,
        search=new,
    )


def evaluate(study, route, origin, pair):
    """No access to the road index, ground truth, subsequent motion or outcomes."""
    setup = study.setup
    plans = drive.survey(route, origin, pair, setup, ("selected", "candidate"))
    prior = plans["selected"][0]
    candidate, inputs, review = plans["candidate"]
    fallback = False
    preview = None
    if candidate.held:
        chosen = gate.evaluate(
            route, origin, prior, review, setup.residuals, study.weights
        )
        fallback = chosen["fallback"] == "selected"
        if not fallback and candidate.reason in gate.CLEARANCE_HOLDS:
            preview = drive.previous.stereo.measure.read(pair).patch.preview
    decision = rescue.select(
        route, origin, review, fallback, preview, inputs["raised"], setup.residuals
    )
    if decision.review is not None:
        plans["rescue"] = (decision.review.proposal, inputs, decision.review)
    return plans, decision


def describe(index, plans, decision):
    choices = assign(plans["selected"][0], decision)
    records = {}
    for key, (plan, _, view) in plans.items():
        records[key] = dict(
            held=plan.held,
            reason=plan.reason,
            command=drive.reference_key(plan.command),
            offsets=None if plan.knots is None else list(plan.knots),
            support=plan.support,
            demand=plan.demand,
            sweep=drive.describe(view),
        )
    return dict(
        index=index,
        choices=choices,
        plans=records,
        search=dict(
            reason=decision.reason,
            candidates=decision.searched,
            geometry_pass=decision.geometry_pass,
            supported=decision.supported,
            strict=decision.strict,
        ),
    )


def screen(study, spec, i):
    c, opts = drive.previous.S.course(spec["seed"], spec["part"], i)
    origin, pair = drive.previous.stereo.parked(c, opts)
    plans, decision = evaluate(study, c.route, origin, pair)
    return describe(i, plans, decision), dict(pair=pair, origin=origin)


def schedule(screenings):
    """Index only real drives. A retained hold is one fully simulated option."""
    jobs = []
    for row, _ in screenings:
        actions = row["choices"]
        if row["plans"]["candidate"]["held"] != bool(actions):
            raise ValueError("missing or extraneous declined request")
        if not actions:
            continue
        if set(actions) != set(POLICIES) or set(actions.values()) - set(SOURCES):
            raise ValueError("unexpected rescue selection")
        jobs.extend(
            (row["index"], name) for name in SOURCES if name in actions.values()
        )
    return jobs


def trial_store(repo, jobs):
    recipe = dict(
        repo.recipe,
        format="swept-rescue-drives-1",
        arm="triggered",
        survey=repo.inventory()[1],
        groups=len(jobs),
        requests=repo.recipe["groups"],
    )
    return blocks.Archive(
        repo.folder.parent / "trials", recipe, drive.previous.validate
    )


def audit_survey(study, spec, screenings):
    @lru_cache(maxsize=1)
    def load(i):
        row, images = screenings[i]
        c, opts = drive.previous.S.course(spec["seed"], spec["part"], i)
        plans, decision = evaluate(study, c.route, images["origin"], images["pair"])
        if describe(i, plans, decision) != row:
            raise ValueError("different preflight survey")
        return c, opts, plans

    return load


def simulate(study, seed, course, opts, index, selected):
    previous = drive.previous
    plan, inputs, review = selected
    start = previous.S.departure.Start(plan, inputs["pair"], inputs["origin"])
    errors = previous.S.noise(seed, index)
    rule = drive.method("selected", study.setup.suite)
    trial, event = previous.drive(
        course, opts, start, errors, rule, 0, study.setup.suite.reader
    )
    row, raw = previous.driving.collect(
        course, index, (previous.METHOD,), lambda _name: trial.run
    )
    row.update(
        views=trial.views,
        lost=list(opts.lost),
        optics=asdict(opts.exposure),
        perturbations=scene.identify(errors),
        event=event,
        sweep=drive.describe(review),
    )
    raw.update({k: v[None] for k, v in {**trial.evidence, **inputs}.items()})
    return row, raw


def publish(study, root, name, verify=False):
    repo = survey_store(study, root, name)

    def progress(stage):
        return lambda i, t: print(name, stage, i, round(t, 2), flush=True)

    screen_key = repo.publish(
        lambda i: screen(study, repo.recipe, i),
        verify=verify,
        progress=progress("screen"),
    )
    screenings = list(repo.read())
    jobs = schedule(screenings)
    lookup = audit_survey(study, repo.recipe, screenings)
    trials = trial_store(repo, jobs)

    def record(i):
        road, source = jobs[i]
        course, opts, plans = lookup(road)
        row, arrays = simulate(
            study, repo.recipe["seed"], course, opts, road, plans[source]
        )
        return dict(index=i, road=road, source=source, record=row), arrays

    key = trials.publish(record, verify=verify, progress=progress("simulate"))
    print(name, screen_key, key, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    study = Study.open(args)
    for name in PILOT if args.pilot else BLOCKS:
        publish(study, args.out, name, args.verify)


if __name__ == "__main__":
    main()
