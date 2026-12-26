"""Paired synthetic transfers from independently frozen camera proposals."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from grip_recourse.bench import timed
import numpy as np
from rover_replay.records import canonical, digest, natural
from static_witness import trial as T

from . import planner as P, reader as R

SIZES = dict(matched=192, appearance=128, negative=72)
START = 1299100000
PILOT = 1299120000
CASES = ("nominal", "moved", "common")


@dataclass(frozen=True)
class Context:
    models: T.Inputs
    bank: R.Bank

    @classmethod
    def load(cls):
        # The software pilot and study use exactly the same issued weights.
        return cls(T.Inputs.load(R.MODEL, False), R.Bank.build(cache=False))


def fixture(part, i, pilot):
    natural(i, 0, (12 if pilot else SIZES[part]) - 1)
    base = T.O.T.fixture(part, i, pilot)
    seed = (PILOT if pilot else START) + 1000 * list(SIZES).index(part) + i
    return replace(base, seed=seed)


def views_for(item):
    spec, rgb, z = T.O.calibrate.unpack(item)
    identity = digest(canonical(spec))
    return identity, (dict(spec, run_id="hold-" + identity[:20]), rgb, z)


def pair(first, second, order):
    calls = (second, first) if order % 2 else (first, second)
    x, y = [timed(f) for f in calls]
    (a, da), (b, db) = (y, x) if order % 2 else (x, y)
    return a, b, dict(reference=da.tolist(), combined=db.tolist())


def freeze(views, readers, point, index):
    """Do not pass the scene, its hidden label, or any execution result."""

    def fixed():
        return P.G.original(views, readers, point)

    def all_choices():
        return P.plan(views, readers, point)

    (source, direct), proposal, times = pair(fixed, all_choices, index)
    report = proposal.record()
    if report["choices"]["fixed"] != P.key(direct):
        raise ValueError("changed original projected release")
    if source.reason in P.G.RECONSIDER:
        older = P.G.review(views, readers, point)
        i = P.G.indices(older.candidates)["first"]
        first = None if i is None else older.candidates[i].choice
        if report["choices"]["contact"] != P.key(first):
            raise ValueError("changed first passing replacement")
    return proposal, report, times


def post(window, feedback, old, prepared, receipt, env, order):
    def original():
        return T.single.assess(old, window, feedback, env.models.models, env.bank)

    def combined():
        return R.assess(old, receipt, window, feedback, env.models.models, env.bank)

    def ready():
        return R.assess(
            prepared, receipt, window, feedback, env.models.models, env.bank
        )

    calls = (("reference", original), ("combined", combined), ("prepared", ready))
    i = order % len(calls)
    values, times = {}, {}
    for name, evaluate in calls[i:] + calls[:i]:
        values[name], dt = timed(evaluate)
        times[name] = dt.tolist()
    answer = values["combined"]
    if any(canonical(v) != canonical(answer) for v in values.values()):
        raise ValueError("changed terminal evidence or decision")
    # Separate, untimed full 301 × 301 observer that fits prior to the veto.
    survey = T.Y.compare(old, window, window.evaluate(feedback), env.models.models)
    T.single.verify(answer, survey)
    return answer, survey, times


def observe(item, views, run, request, obs, marker, prepared, receipt, env, order):
    eyes = views[0]["cameras"]
    cameras = T.survey.reported(eyes, None, item.seed, "nominal")
    frames, projection = T.F.render(item, run, obs, eyes, env.models.centers)
    if not 0 <= projection <= 1e-8:
        raise ValueError("different target projection under paired error")
    samples = T.F.readings(run, obs, item.seed)
    slides = T.O.gripper(run.result.get("trace", ()), obs)
    clock = T.S.clock(obs.timestamps())
    results, full, times = {}, {}, {}
    for i, key in enumerate(CASES):
        exposure = frames[T.exposure(key)]
        window = T.L.Window(
            cameras,
            exposure.depth,
            slides,
            exposure.images,
            marker,
            env.models.profile,
            env.models.centers,
            clock,
        )
        feedback = T.report(samples, request, item.seed, key)
        answer, survey, times[key] = post(
            window, feedback, (eyes, views[2]), prepared, receipt, env, order + i
        )
        results[key] = dict(
            sensor=T.S.sensor(cameras, exposure),
            reference=digest(canonical(survey)),
            answer=answer,
        )
        full[key] = survey
    return cameras, frames, results, full, times


def transfer(item, views, choice, point, before, receipt, env, index):
    run, request = T.F.launch(item, choice)
    obs = T.G.prior.follow(run, item.seed)
    eyes = views[0]["cameras"]
    cameras = T.survey.reported(eyes, None, item.seed, "nominal")
    z, observations, stamps = None, {}, {}
    packet = ((item, choice, run, obs, cameras, {}), {})
    if len(obs.window) == 5:
        cameras, frames, observations, full, stamps = observe(
            item, views, run, request, obs, point, before, receipt, env, index
        )
        z = frames["nominal"].depth
        packet = ((item, choice, run, obs, cameras, frames), full)
    lock = digest(canonical(observations))
    applied = obs.force_n is not None and T.G.prior.magnitude(item.seed) > 0
    raw = T.O.measure(run, obs, cameras, z, applied)
    # Visibility, material and the simulated physical endpoint are scoring inputs only.
    T.G.prior.label(item, choice, run, obs, raw, point)
    d = choice.release
    initial = T.O.T.outcome(d, run.result, run.witness, raw["visible"])
    if initial["xy_mm"] is None:
        error = None
    else:
        target = P.W.C.axes(d) @ point
        error = float(np.linalg.norm(np.subtract(initial["xy_mm"], target)))
    reading = dict(
        raw=raw,
        before_error_mm=error,
        before_xy_mm=initial["xy_mm"],
        observed=observations,
        lock=lock,
        before_digest=digest(canonical(initial)),
    )
    return reading, stamps, packet


def evaluate(part, i, env, pilot, *, collect=False):
    item = fixture(part, i, pilot)
    identity, views = views_for(item)
    point = T.O.marker(item.seed)
    selected, plan, times = freeze(views, env.models.prior, point, i)
    frozen = digest(canonical(plan))
    results, captures = {}, {}
    elapsed = dict(planning=times, prepare=None, results={})
    receipt = T.G.fingerprint(views[2])
    if plan["actions"]:
        old = (views[0]["cameras"], views[2])
        prepared, setup = timed(lambda: R.D.Source.prepare(old, receipt))
        elapsed["prepare"] = setup.tolist()
        # A wrong-object proposal counts as an error and never moves.
        if item.label == "pick":
            for choice in selected.choices.values():
                key = P.key(choice)
                if key is None or key in results:
                    continue
                answer, clocks, packet = transfer(
                    item, views, choice, point, prepared, receipt, env, i + len(results)
                )
                results[key] = answer
                elapsed["results"][key] = clocks
                if collect:
                    captures[key] = packet
    if digest(canonical(selected.record())) != frozen:
        raise ValueError("a frozen action changed after physics")
    return (
        dict(
            index=i,
            scene=asdict(item),
            receipt=identity,
            source_depth=receipt,
            plan=plan,
            planning_sha256=frozen,
            results=results,
        ),
        elapsed,
        captures,
    )
