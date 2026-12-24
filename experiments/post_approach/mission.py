"""Paired drive and stop inspection in an isolated articulated simulation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from types import SimpleNamespace

import numpy as np

from contact_study.replay import THRESHOLD_N
from corridor_study import experiment
from rover_replay.records import digest
from trajectory_study import trials
from trajectory_study.simulate import TICKS
from . import arrival, capture, optics, physical, target

ARMS = ("fixed", "mapped", "map_region", "sighted", "region", "reserve")
INSPECT = ("fixed", "region")
AUX = ("legacy", "classic", "narrow")
DELAY = 26
XY_LIMIT = 0.05


def conditions(seed, part, index):
    stress = part == "offset"
    c = trials.course(seed, "combined" if stress else part, index)
    scene = capture.draw(seed, index, c.route, stress=stress)
    return c, replace(
        scene, request=replace(scene.request, run=f"{part}-{scene.request.run}")
    )


@dataclass(frozen=True)
class Start:
    request: arrival.Request
    hint: arrival.Hint
    receipts: tuple[str, ...]

    @classmethod
    def measure(cls, course, scene):
        request, tape, hint = capture.departure(course, scene, delay=DELAY)
        return cls(request, hint, tape.receipts)

    def plan(self, arm, request):
        """Only an ID, a map coordinate and a bounded sighting reach the planner."""
        if arm not in ARMS:
            raise ValueError("unknown approach")
        if arm == "fixed":
            return None
        if arm in ("mapped", "map_region"):
            return target.Target(request.map_xy, flexible=arm == "map_region")
        if (
            request.stop_ms != self.request.stop_ms + TICKS * arrival.PERIOD
            or request.prior is not None
            or self.hint.request != self.request
        ):
            return target.Target(None, "wrong_survey")
        # Compare all properties of the later request with the associated
        # departure request, including session, calibration epoch and ID.
        first = replace(
            request,
            run=request.run + "-first",
            stop_ms=self.request.stop_ms,
            prior=None,
        )
        return target.visual(
            first,
            self.hint,
            self.request.stop_ms + DELAY,
            flexible=arm != "sighted",
            widen=0.11 if arm == "reserve" else 0.0,
        )


def drive(c, bank, plan, session, *, retain=False):
    if plan is None:
        return bank.trial(c, "learned", session, retain=retain)
    return experiment.attempt(
        c,
        "region",
        bank.controls["rolling"],
        cfg=bank.settings,
        mapper=bank.maps["learned"],
        controller="adaptive",
        retain=retain,
        session=session,
        region=plan,
    )


def association(scene, plan, arm):
    if arm in ("fixed", "mapped", "map_region"):
        return scene
    return replace(scene, request=replace(scene.request, prior=plan.xy))


def inspection(trace, scene, held, extra=False):
    """The image simulator sees the post. Only its sensor packets reach check."""
    shots = {}
    checks = {}
    for name in ("wide", "narrow") if extra else ("wide",):
        camera = optics.lens(name)
        tape = capture.record(trace, scene, camera)
        shots[name] = list(tape.receipts)

        def observe(*, rule="bracket", observer="checked"):
            answer = arrival.check(
                scene.request,
                tape,
                camera.horizon,
                now=scene.request.stop_ms + DELAY,
                held=held,
                rule=rule,
                observer=observer,
            )
            return asdict(answer)

        checks[name] = observe()
        if name == "wide" and extra:
            checks["legacy"] = observe(rule="legacy")
            checks["classic"] = observe(observer="classic")
    return dict(shots=shots, checks=checks)


def trace_view(raw):
    """Only synchronized states used for the observation and independent scores."""
    return SimpleNamespace(
        **{k: raw[k] for k in ("commands", "pose", "rates", "twist", "qpos")}
    )


def record(run):
    z = run.physical.trace
    return dict(
        qpos=z.qpos,
        pose=z.pose,
        commands=z.commands,
        twist=z.twist,
        rates=z.rates,
        tilt=z.tilt,
        belly=z.belly,
        normal=z.normal,
        intended=run.intended,
        peak=run.contact.peak,
    )


def station(scene):
    return (scene.post.east, scene.post.north)


def assess(check, gap, scene, raw, held):
    """Independent physical outcome. Never called while choosing the drive."""
    indicated = not check["reason"]
    near = gap["minimum"]["lo_m"] < arrival.TOO_NEAR
    far = gap["final"]["hi_m"] > arrival.TOO_FAR
    stop = raw["twist"][-10:]
    rest = bool(
        np.max(np.linalg.norm(stop[:, :2], axis=1)) <= 0.025
        and np.max(abs(stop[:, 2])) <= 0.04
    )
    strike = bool(raw["peak"].max() > THRESHOLD_N)
    valid = not (near or far or held or strike) and rest
    error = math.dist(check["xy"], station(scene)) if indicated else None
    matched = indicated and error <= XY_LIMIT
    good = valid and matched
    return dict(
        success=good,
        indicated=indicated,
        incorrect=indicated and not good,
        range_error=indicated and (near or far),
        too_near=near,
        too_far=far,
        error_m=error,
        wrong_axis=indicated and not matched,
        strike=strike,
        stable=rest,
        physical=valid,
    )


def run_arm(c, scene, start, bank, arm, session, *, retain=False):
    plan = start.plan(arm, scene.request)
    run = drive(c, bank, plan, session, retain=retain)
    selected = association(scene, plan, arm)
    raw = record(run)
    held = run.physical.held_at is not None
    evidence = inspection(run.physical.trace, selected, held, arm in INSPECT)
    gap = asdict(physical.measure(c.ground, raw["qpos"], station(scene)))
    outcome = {
        key: assess(check, gap, scene, raw, held)
        for key, check in evidence["checks"].items()
    }
    results = dict(
        summary=run.summary(),
        terminal=getattr(run.proposal, "terminal", None),
        trace=trials.fingerprint(run.physical),
        gap=gap,
        outcome=outcome,
        **evidence,
    )
    return run, results, raw


def run_scene(recipe, bank, i):
    c, scene = conditions(recipe["seed"], recipe["part"], i)
    start = Start.measure(c, scene)
    records = {}
    arrays = []
    image = None
    for arm in ARMS:
        run, report, raw = run_arm(c, scene, start, bank, arm, scene.request.run)
        frame = digest(run.initial_image.tobytes())
        if image is not None and frame != image:
            raise ValueError("different initial terrain")
        image = frame
        arrays.append(raw)
        records[arm] = report
    row = dict(
        index=i,
        reference=asdict(c.route),
        scene=asdict(scene),
        survey=asdict(start),
        first=image,
        arms=records,
    )
    return row, {k: np.stack([r[k] for r in arrays]) for k in arrays[0]}
