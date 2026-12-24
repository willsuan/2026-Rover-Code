"""Drive the same physical camera rig with a position-only intervention."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import math

import cv2
import numpy as np

from camera_tracking import archive, simulate as S
from rover_replay.records import digest, canonical
from stereo_height import drive as stereo
from study_io import blocks, driving
from visual_motion import scene

from . import cache, model, observer

PARTS = ("combined", "repeat", "test", "changed", "bands", "soft")
ARMS = ("prior", "spectral", "guarded", "selected", "late")
RULE = "tuned"
METHOD = stereo.original.METHOD
EXTRA = {"endpoints": ("u1", (2, *stereo.SHAPE)), "applied": ("f8", (S.COUNT, 3))}


@dataclass(frozen=True)
class Setup:
    survey: stereo.Survey
    reader: model.Model

    @classmethod
    def open(cls, folder, previous, weights, pilot=False):
        return cls(
            stereo.Survey.open(folder, previous, pilot),
            model.Model.load(weights, pilot=pilot),
        )


def validate(raw, n):
    for name, (dtype, shape) in EXTRA.items():
        z = raw[name]
        if (
            z.dtype != np.dtype(dtype)
            or z.shape != (n, 1, *shape)
            or not np.isfinite(z).all()
        ):
            raise ValueError("invalid returned frame or pose")
    stereo.validate({k: v for k, v in raw.items() if k not in EXTRA}, n)


def store(root, part, arm, suite, native=True):
    if part not in PARTS or arm not in ARMS:
        raise ValueError("unknown recovery condition")
    pilot = suite.survey.pilot
    track = "combined" if part == "repeat" else part
    seed = (771989, 772001) if pilot else (771941, 771961)
    doc = archive.spec(track, METHOD, None, pilot=pilot, native=native)
    doc.update(
        format="recovery-drive-1",
        seed=seed[int(part == "repeat")],
        arm=arm,
        selection=suite.survey.key,
        prior=suite.survey.prior_key,
        reader=suite.reader.key,
        method=suite.reader.method if arm in ("selected", "late") else arm,
        lag=2 if arm == "late" else 0,
        stage=part,
        geometry=RULE,
        dependencies=cache.identity(),
        modules={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (observer, model, stereo)
        },
        experiment=digest(Path(__file__).read_bytes()),
    )
    return blocks.Archive(root / arm / part, doc, validate)


def rotate_change(yaw, correction):
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = correction
    return np.array([c * dx - s * dy, s * dx + c * dy, 0.0])


def drive(c, opt, start, errors, method, lag, reader):
    """Follow the original tick and hold semantics. Never expose truth to Tracker."""
    rig = S.Inspector(c.ground, S.Motor(**c.motor))
    state = rig.prefix(S.HISTORY)
    if not np.array_equal(state.pose + c.poses[0], start.pose):
        raise ValueError("different initial pose")
    plan = start.proposal
    rates, noise = errors
    gyro = np.empty((S.TICKS + 1, 3))
    gyro[0] = rig.data.qvel[3:6] + rates[0]
    up = rig.data.body("base_link").xmat.reshape(3, 3)[2].copy() + noise
    renderer = None if plan.held else S.R.Renderer(opt.seed, opt.exposure)
    views = []

    def frame(index):
        if renderer is None or index in opt.lost:
            return None
        pair = renderer.capture(rig, index)
        views.extend((pair.left, pair.right))
        return pair

    tracker = observer.Tracker(up, frame(0), method, reader)
    pose = start.pose.copy()
    raw = [pose]
    released = None
    shift = np.zeros(3)
    event = None
    pair = np.zeros((2, *stereo.SHAPE), "u1")
    held = 0 if plan.held else None
    reason = plan.reason
    states = [state]
    events = []
    commands = np.zeros((S.TICKS, 2))
    block = np.zeros((S.route.LENGTH, 2), "f4")
    motion = np.zeros((S.route.LENGTH, 3), "f4")
    images = np.zeros((S.route.LENGTH, 4, 14), "f4")
    quality = np.zeros((S.route.LENGTH, 8), "f4")
    feedback = np.zeros((S.COUNT, 3))
    applied = np.zeros_like(feedback)
    scheduled = np.zeros_like(block)
    proposals = []
    forecasts = []
    for at in range(S.route.LENGTH):
        if held is None and at < S.route.MOVING and at % S.route.INTERVALS == 0:
            j = at // S.route.INTERVALS
            feedback[j] = pose
            corrected = (
                pose + shift if released is not None and at >= released else pose
            )
            applied[j] = corrected
            target = plan.command.target(at, corrected)
            action = S.Q.decision(
                METHOD,
                target,
                block[:at],
                motion[:at],
                proposals[-1] if proposals else None,
            )
            events.append(S.Event(at, corrected.copy(), action, None))
            proposals.append(action.requests)
            forecasts.append(action.predicted)
            scheduled[at : at + S.route.INTERVALS] = action.requests[
                : S.route.INTERVALS
            ]

        begin = at * S.BLOCK
        end = begin + S.BLOCK
        for k in range(begin, end):
            if held is None:
                commands[k] = scheduled[at]
            if np.max(abs(commands[k])) > S.route.MAX_SPEED + 1e-6:
                raise ValueError("simulated request outside limit")
            state = rig.tick(*map(float, commands[k]))
            states.append(state)
            gyro[k + 1] = rig.data.qvel[3:6] + rates[k + 1]
            if held is None and (state.belly or state.tilt > S.TILT_LIMIT):
                held = k + 1
                reason = "contact" if state.belly else "tilt"
        index = at + 1
        step = tracker.update(
            index, commands[begin:end], gyro[begin : end + 1], frame(index)
        )
        current = step.prior
        pose = S.world(start.pose, current.motion.pose)
        raw.append(pose)
        block[at] = current.summary[:2]
        motion[at] = (*current.motion.velocity, current.motion.yaw_rate)
        images[at] = current.optical.solutions
        quality[at] = current.optical.quality
        if step.adjustment is not None:
            if event is not None or step.exposure is None:
                raise ValueError("study expects one bounded gap")
            e = step.exposure
            anchor = index - e.blocks
            released = index + lag
            shift = rotate_change(raw[anchor][2], step.adjustment.correction)
            event = dict(
                anchor=anchor,
                received=index,
                release=released,
                **asdict(step.adjustment),
            )
            pair = e.pixels
        if not np.allclose(
            S.world(start.pose, step.pose), pose + shift, atol=1e-10, rtol=0.0
        ):
            raise ValueError("inconsistent body correction")

    trace = S.Trace.stack(commands, states)
    wanted = c.route.sample(np.arange(S.TICKS + 1) / S.BLOCK)[0]
    actual = S.Rollout(trace, events, held, reason, wanted)
    contacts = rig.contacts()
    run = S.experiment.Run(
        plan,
        actual,
        S.experiment.desired(plan.command, wanted),
        contacts,
        contacts.summary(rig.model),
        start.image,
        start.pose,
    )
    record = dict(
        up=up,
        gyro=gyro,
        images=images,
        quality=quality,
        motion=motion,
        feedback=feedback,
        applied=applied,
        endpoints=pair,
        offers=np.frombuffer(bytes.fromhex(scene.identify(proposals)), dtype="u1"),
        predictions=np.frombuffer(bytes.fromhex(scene.identify(forecasts)), dtype="u1"),
    )
    return S.Recording(run, record, scene.identify(views)), event


def produce(recipe, bank, suite, index):
    seed = recipe["seed"]
    c, opt = S.course(seed, recipe["part"], index)
    origin, pair = stereo.parked(c, opt)
    plan, inputs = suite.survey.plan(RULE, c.route, origin, pair, bank.settings)
    start = S.departure.Start(plan, pair, origin)
    err = S.noise(seed, index)
    trial, event = drive(
        c, opt, start, err, recipe["method"], recipe["lag"], suite.reader
    )
    row, raw = driving.collect(c, index, (METHOD,), lambda name: trial.run)
    if recipe["arm"] == "prior":
        # An independent run under the unchanged prior checks the new harness.
        old = S.drive(c, opt, start, err, METHOD)
        old_row, old_raw = driving.collect(c, index, (METHOD,), lambda name: old.run)
        if (
            canonical(row) != canonical(old_row)
            or trial.views != old.views
            or any(not np.array_equal(raw[k], v) for k, v in old_raw.items())
            or any(
                not np.array_equal(trial.evidence[k], v)
                for k, v in old.evidence.items()
            )
        ):
            raise ValueError("different original tracking baseline")
    row.update(
        views=trial.views,
        lost=list(opt.lost),
        optics=asdict(opt.exposure),
        perturbations=scene.identify(err),
        event=event,
    )
    raw.update({k: v[None] for k, v in {**trial.evidence, **inputs}.items()})
    return row, raw


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "previous", "weights", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("arms", nargs="+", choices=ARMS)
    p.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    for key in ("pilot", "portable", "verify"):
        p.add_argument("--" + key, action="store_true")
    a = p.parse_args()
    suite = Setup.open(a.folder, a.previous, a.weights, a.pilot)
    bank = S.setup(not a.portable)
    for arm in a.arms:
        for part in a.parts:
            repo = store(a.out, part, arm, suite, not a.portable)
            key = repo.publish(
                lambda i: produce(repo.recipe, bank, suite, i),
                verify=a.verify,
                progress=lambda n, t: print(
                    arm, part, n, repo.recipe["groups"], round(t, 2), flush=True
                ),
            )
            print(arm, part, key, flush=True)


if __name__ == "__main__":
    main()
