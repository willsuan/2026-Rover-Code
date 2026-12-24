"""One preflight decision followed by two fixed, separate observation schedules."""

from __future__ import annotations

from dataclasses import dataclass, asdict, replace
import math

import numpy as np

from rover_dynamics.run import Motor, Trace, PERIOD_MS
from rover_dynamics.episodes import HISTORY
from rover_replay import clearance, passage
from rover_replay.records import digest, finite
from clearance_study import inspection
from corridor_study import experiment
from contact_study.instrumented import Inspector
from post_approach import mission, capture, optics, physical, target, closeout
from progress_study.flights import course
from trajectory_study import trials
from trajectory_study.simulate import TICKS, TILT_LIMIT

EXTRA = 20
TOTAL = TICKS + EXTRA
SHORT = 1.175
ARMS = ("map", "centered", "sight", "close", "buffered")
WAIT = {"base": TICKS, "longer": TOTAL}


def exercise(seed, part, index):
    stress = part == "offset"
    c = course(seed, "combined" if stress else part, index)
    scene = capture.draw(seed, index, c.route, stress=stress)
    req = replace(scene.request, run=f"{part}-{scene.request.run}")
    return c, replace(scene, request=req)


@dataclass(frozen=True)
class Goal(target.Target):
    """Use the same search with a separate, explicitly bounded aim domain."""

    def __post_init__(self):
        if (
            self.aim not in (SHORT, target.AIM)
            or self.flexible is not True
            or self.widen not in (0.0, 0.11)
            or (self.xy is None) != bool(self.why)
        ):
            raise ValueError("terminal margin settings")
        if self.xy is not None and (len(self.xy) != 2 or not finite(*self.xy)):
            raise ValueError("invalid center")


@dataclass(frozen=True)
class Survey:
    original: mission.Start

    def plan(self, name, req):
        if name not in ARMS:
            raise ValueError("comparison arm")
        source = "map_region" if name in ("map", "centered") else "region"
        base = self.original.plan(source, req)
        return Goal(
            base.xy,
            base.why,
            target.AIM if name in ("map", "sight") else SHORT,
            0.11 if name == "buffered" else 0.0,
        )

    def associate(self, name, scene):
        plan = self.plan(name, scene.request)
        if name in ("map", "centered"):
            return scene
        return replace(scene, request=replace(scene.request, prior=plan.xy))


def configuration(cfg, name):
    if name not in ARMS:
        raise ValueError("comparison arm")
    return replace(cfg, reserve=0.080) if name == "buffered" else cfg


def extend(c, raw):
    rig = Inspector(c.ground, Motor(**c.motor))
    states = [rig.prefix(HISTORY)]
    commands = np.vstack((raw["commands"], np.zeros((EXTRA, 2))))
    for left, right in commands:
        states.append(rig.tick(left, right))
    trace = Trace.stack(commands, states)
    result = {
        k: getattr(trace, k)
        for k in (
            "pose",
            "qpos",
            "rates",
            "normal",
            "twist",
            "tilt",
            "commands",
            "belly",
        )
    }
    result["peak"] = rig.contacts().peak
    result["intended"] = np.vstack(
        (raw["intended"], np.repeat(raw["intended"][-1:], EXTRA, 0))
    )
    for key, data in raw.items():
        if not np.array_equal(result[key][: len(data)], data):
            raise ValueError("state history diverged " + key)
    return result


def cut(raw, n):
    if n not in WAIT.values():
        raise ValueError("observation duration")
    return {k: x[: n if k in ("commands", "peak") else n + 1] for k, x in raw.items()}


def measure(scene, raw, held):
    camera = optics.lens("wide")
    record = capture.record(mission.trace_view(raw), scene, camera)
    old = capture.estimate(scene, record, camera, held=held)
    check = old
    if old.near_m is not None:
        observations, H = inspection.recover(
            scene.request,
            record,
            camera.horizon,
            scene.request.stop_ms + mission.DELAY,
            old,
        )
        lower, upper, why = inspection.determine(
            observations, clearance.Projection(H).bounds
        )
        check = replace(old, near_m=lower, far_m=upper, reason=why)
    return dict(check=asdict(check), shots=list(record.receipts), original=asdict(old))


def classify(c, scene, name, raw, held, evidence):
    gap = asdict(physical.measure(c.ground, raw["qpos"], mission.station(scene)))
    req = scene.request
    trip = passage.Trip(
        req.run + "-" + name,
        1,
        req.epoch,
        "solver-2ms",
        HISTORY * PERIOD_MS,
        req.stop_ms,
        req.marker,
    )
    events = closeout.encode(raw["peak"])
    review = closeout.review(trip, events, evidence["check"], held)
    accepted = review.current(trip, req.stop_ms + mission.DELAY)
    score = mission.assess(evidence["check"], gap, scene, raw, held)
    old = mission.assess(evidence["original"], gap, scene, raw, held)
    if (
        accepted != (score["indicated"] and not score["strike"])
        or score["success"]
        and not accepted
    ):
        raise ValueError("conflicting passage evidence")
    last = raw["twist"][-10:]
    return dict(
        gap=gap,
        score=score,
        previous=old,
        complete=accepted,
        review=review.reason,
        remaining=accepted and not score["success"],
        speed=float(np.linalg.norm(last[:, :2], axis=1).max()),
        turn=float(abs(last[:, 2]).max()),
    )


def at(scene, raw, ticks):
    data = cut(raw, ticks)
    held = bool(data["belly"].any() or (data["tilt"] > TILT_LIMIT).any())
    req = replace(scene.request, stop_ms=(HISTORY + ticks) * PERIOD_MS)
    return replace(scene, request=req), data, held


def scene(recipe, bank, index):
    c, trial = exercise(recipe["seed"], recipe["part"], index)
    start = mission.Start.measure(c, trial)
    survey = Survey(start)
    details = {}
    traces = []
    initial = None
    for arm in ARMS:
        plan = survey.plan(arm, trial.request)
        profile = configuration(bank.settings, arm)
        run = experiment.attempt(
            c,
            "region",
            bank.controls["rolling"],
            cfg=profile,
            mapper=bank.maps["learned"],
            controller="adaptive",
            session=trial.request.run,
            region=plan,
        )
        observation = digest(run.initial_image.tobytes())
        if initial is not None and initial != observation:
            raise ValueError("different initial images")
        initial = observation
        data = extend(c, mission.record(run))
        traces.append(data)
        point = survey.associate(arm, trial)
        checks = {}
        for label, n in WAIT.items():
            location, segment, incident = at(point, data, n)
            held = run.proposal.held or incident
            sample = measure(location, segment, held)
            scores = classify(c, location, arm, segment, held, sample)
            checks[label] = dict(evidence=sample, outcome=scores)
        if set(checks["base"]["evidence"]["shots"]) & set(
            checks["longer"]["evidence"]["shots"]
        ):
            raise ValueError("overlapping inspection receipts")
        extra = math.dist(data["pose"][TICKS, :2], data["pose"][-1, :2])
        details[arm] = dict(
            summary=run.summary(),
            terminal=getattr(run.proposal, "terminal", None),
            trace=trials.fingerprint(run.physical),
            extra_m=extra,
            checks=checks,
        )
    return dict(
        index=index,
        reference=asdict(c.route),
        scene=asdict(trial),
        survey=asdict(start),
        first=initial,
        arms=details,
    ), {k: np.stack([row[k] for row in traces]) for k in traces[0]}
