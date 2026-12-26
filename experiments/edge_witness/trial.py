"""Pair hypothetical peripheral measurements with locked static-depth decisions."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest
from study_io.blocks import Archive
from static_witness import trial as T

from . import reader as Y, source as X, support as P


@dataclass(frozen=True)
class Condition:
    central: str
    stream: str
    eyes: tuple[int, ...] = (0, 1)
    offset: str = "none"


def conditions():
    result = {
        "nominal": Condition("nominal", "fixed"),
        "coupled": Condition("coupled", "fixed"),
        "small_common": Condition("small_common", "fixed"),
    }
    for key, stream in (("moved", "moved"), ("common", "fixed")):
        result[key] = Condition(key, stream)
        moving = "moving_" + key
        result[moving] = Condition(moving, moving)
        result["skirt_" + key] = Condition(key, "skirt_" + key)
        for name, eyes in (("first", (0,)), ("second", (1,)), ("blind", ())):
            result[name + "_" + key] = Condition(key, stream, eyes)
        for shift in X.SHIFTS:
            result[shift + "_" + key] = Condition(key, stream, offset=shift)
    return result


CASES = conditions()


@dataclass(frozen=True)
class Inputs:
    static: T.Inputs
    cameras: list
    plans: dict

    @classmethod
    def load(cls, model, pilot):
        cameras, plans = Y.survey()
        if T.E.IGNORE_MM != P.ACTIVE_MM:
            raise ValueError("different activation rule")
        return cls(T.Inputs.load(model, pilot), cameras, plans)


def reconstruct(part, central, inputs, pilot):
    """Recover only terminal geometry. Never replace an original measurement."""
    item = T.G.scene(part, central["index"], pilot)
    plan, choice, views = T.O.approach(item, inputs.static.prior)
    if (
        digest(canonical(plan)) != central["receipt"]
        or views[0]["cameras"] != inputs.cameras
        or T.G.fingerprint(views[2]) != central["sources"]["before"]
    ):
        raise ValueError("different original camera history")
    run, request = T.F.launch(item, choice)
    obs = T.G.prior.follow(run, item.seed)
    cameras = T.survey.reported(inputs.cameras, None, item.seed, "nominal")
    read = T.O.measure(
        run,
        obs,
        cameras,
        None,
        obs.force_n is not None and T.G.prior.magnitude(item.seed) > 0,
    )
    before = central["measurements"][T.S.RAW]
    physical = {k: v for k, v in read.items() if k not in ("depth", "view")}
    if (
        len(obs.window) != P.BURST
        or canonical(physical) != canonical({k: before[k] for k in physical})
        or T.F.report(T.F.readings(run, obs, item.seed), request, item.seed, "nominal")
        != central["observed"]["nominal"]["reference"]["feedback"]
    ):
        raise ValueError("physical transfer, follow-up or telemetry changed")
    T.G.prior.label(item, choice, run, obs, read, plan["marker_mm"])
    if canonical(read) != canonical(dict(before, depth=None, view=None)):
        raise ValueError("physical witness changed")
    return item, run, obs


def proposal(central, case):
    original = central["observed"][case.central]
    return T.change(original, "history"), original["gates"]["learned"]["reason"]


def sample(archive, plan, case):
    return archive.read(plan, case.stream, offset=case.offset, eyes=case.eyes)


def compare(archive, central, plans):
    times = central["measurements"][T.S.RAW]["timestamps"]
    output = {}
    for key, case in CASES.items():
        candidate, prior = proposal(central, case)
        decisions = {}
        for width, plan in plans.items():
            depth = sample(archive, plan, case)
            decision = Y.assess(plan, depth, candidate, prior)
            packet = Y.packet(times, plan, depth, candidate, prior)
            decisions[str(width)] = dict(
                **decision, packet=digest(canonical(packet) + b"\n")
            )
        output[key] = decisions
    return output


def evaluate(part, central, inputs, pilot):
    replay = None
    decisions, checks, samples = {}, {}, {}
    if central["observed"]:
        item, run, obs = reconstruct(part, central, inputs, pilot)
        replay = X.generate(item, run, obs, inputs.cameras, inputs.plans, audit=pilot)
        decisions = compare(replay, central, inputs.plans)
        samples = {key: T.G.fingerprint(z) for key, z in replay.depths.items()}
        checks = replay.checks
    result = dict(
        index=central["index"],
        original=digest(canonical(central)),
        observations=decisions,
        streams=samples,
        checks=checks,
        seal=digest(canonical([decisions, samples])),
    )
    return result, replay


def validate_evidence(evidence, prior, plan, case):
    n = evidence["positive"]
    count = sum(plan.spec()["retained_per_eye"][i] for i in case.eyes)
    if type(n) is not int or not 0 <= n <= count:
        raise ValueError("impossible positive depth count")
    for kind in ("candidate", "identity"):
        d = evidence[kind]
        if not (
            0 <= d["outside"] <= d["contradictions"] <= n
            and 0 <= d["near"] <= n - d["contradictions"]
        ):
            raise ValueError("invalid spatial evidence")
    return Y.answer(evidence, prior)


def vector(row, central, plans, pilot):
    active = bool(central["observed"])
    observations = row["observations"]
    streams = row["streams"]
    if (
        row["index"] != central["index"]
        or row["original"] != digest(canonical(central))
        or set(observations) != (set(CASES) if active else set())
        or set(streams) != (set(X.STREAMS) if active else set())
        or set(row["checks"]) != (set(X.STREAMS) if active and pilot else set())
        or row["seal"] != digest(canonical([observations, streams]))
    ):
        raise ValueError("unmatched original observation")
    result = np.zeros((len(CASES), len(P.WIDTHS), len(Y.VETOES)), dtype=bool)
    if not active:
        return dict(withdraw=result)
    for i, (key, case) in enumerate(CASES.items()):
        proposed, prior = proposal(central, case)
        scores = observations[key]
        if set(scores) != {str(w) for w in P.WIDTHS}:
            raise ValueError("missing sensor width")
        for j, width in enumerate(P.WIDTHS):
            data = scores[str(width)]
            evidence = data["evidence"]
            if (evidence is not None) != Y.active(proposed, prior):
                raise ValueError("changed activation")
            expected = (
                validate_evidence(evidence, prior, plans[width], case)
                if evidence is not None
                else Y.answer(None, prior)
            )
            if expected != data["withdraw"] or len(data["packet"]) != 64:
                raise ValueError("changed peripheral decision")
            result[i, j] = [expected[v] for v in Y.VETOES]
    return dict(withdraw=result)


def repository(folder, part, original, inputs, pilot):
    sizes = T.G.PILOT_SIZES if pilot else T.G.SIZES
    recipe = dict(
        format="outer-depth-study-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        groups=sizes[part],
        chunk=4 if pilot else 8,
        part=part,
        original=original,
        model=inputs.static.model_sha256,
        survey=Y.ISSUED,
        widths=list(P.WIDTHS),
        cases=list(CASES),
        vetoes=list(Y.VETOES),
        sources=T.G.code(T, X, Y, P, X.rays),
        trial=digest(Path(__file__).read_bytes()),
    )

    def validate(arrays, n):
        expected = (n, len(CASES), len(P.WIDTHS), len(Y.VETOES))
        if (
            set(arrays) != {"withdraw"}
            or arrays["withdraw"].shape != expected
            or arrays["withdraw"].dtype != bool
        ):
            raise ValueError("invalid veto summary")

    return Archive(folder / part, recipe, validate)


def load(folder, part, original, central, inputs, pilot):
    db = repository(folder, part, original, inputs, pilot)
    rows = []
    for previous, (row, arrays) in zip(central, db.read(), strict=True):
        expected = vector(row, previous, inputs.plans, pilot)
        if not np.array_equal(arrays["withdraw"], expected["withdraw"]):
            raise ValueError("different vetoes on replay")
        rows.append(row)
    return rows, db.inventory()[1]


def arguments(p):
    T.arguments(p)
    p.add_argument("output", type=Path, help="separate outer observation archive")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("parts", nargs="+", choices=T.G.TEST)
    a = p.parse_args()
    cv.setNumThreads(1)
    inputs = Inputs.load(a.model, a.pilot)

    def generate(i):
        previous = central[i]
        row, _ = evaluate(part, previous, inputs, a.pilot)
        return row, vector(row, previous, inputs.plans, a.pilot)

    for part in a.parts:
        central, original = T.load(a.root, part, inputs.static, a.pilot)
        db = repository(a.output, part, original, inputs, a.pilot)
        result = db.publish(
            generate,
            verify=a.verify,
            progress=lambda n, t: print(part, n, len(central), round(t, 1), flush=True),
        )
        rows, receipt = load(a.output, part, original, central, inputs, a.pilot)
        if receipt != result:
            raise ValueError("archive identity changed")
        print(part, len(rows), receipt)


if __name__ == "__main__":
    main()
