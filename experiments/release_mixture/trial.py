"""Withhold the disturbance and the endpoint until after the receipt is sealed."""

from __future__ import annotations
import argparse
from dataclasses import asdict, replace
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import cv2 as cv
import numpy as np
from optical_release import trial as O, reader as R, score as S, instrument as I
from rover_replay.records import canonical, digest, natural
from study_io.blocks import Archive
from wrist_search import trial as W

from . import reader as M

SIZES = dict(matched=384, appearance=192, negative=72)
START = 1293100000
PILOT = 1293120000
BLIND = "blind"
_SIMULATION = Lock()


def fixture(part, i, pilot=False):
    natural(i, 0, (12 if pilot else SIZES[part]) - 1)
    seed = (PILOT if pilot else START) + 1000 * list(SIZES).index(part) + i
    return replace(O.T.fixture(part, i % O.T.SIZES[part], pilot), seed=seed)


def magnitude(seed):
    """Only the simulator and the validation / scoring path use this key."""
    rng = np.random.default_rng([seed, 991044])
    return 0.0 if rng.random() < 0.20 else float(rng.uniform(1.0, 4.0))


def force(seed):
    strength = magnitude(seed)
    theta = np.random.default_rng([seed, 947111]).uniform(-np.pi, np.pi)
    return (strength * np.array([np.cos(theta), np.sin(theta), 0.0])).tolist()


def follow(run, seed):
    if not O.verified(run):
        return I.stopped(run)
    # The published simulator has a single force constant. Scope its only
    # change to the existing integrator in this dedicated one-worker process.
    strength = magnitude(seed)
    with _SIMULATION, patch.object(I, "NEWTON", strength):
        obs = I.follow(run, seed, strength > 0)
    if list(obs.force_n) != force(seed):
        raise ValueError("incorrect force vector")
    return obs


def freeze(point, selection, jaw, view, limits, distribution):
    inputs = dict(marker_mm=point, selection=selection, jaw=jaw, view=view)
    fixed = S.decisions(point, selection, jaw, view, limits)
    empirical = distribution.predict(point, view, jaw)
    if selection is None:
        empirical["decisions"] = dict.fromkeys(M.METHODS, "withheld")
    return dict(
        observations=digest(canonical(inputs)),
        states=dict(never="withheld", **fixed, **empirical["decisions"]),
        position_score=empirical["position_score"],
    )


def label(item, choice, run, obs, read, point):
    visible = W.visible(item, choice.release.choice.pick.chosen)
    truth = I.labels(run, obs, point) if obs.window else None
    if truth and not visible:
        truth.update(settled=False, hit=False)
    read.update(visible=visible, verified=visible and O.verified(run), truth=truth)


def evaluate(part, i, b, pilot, limits, distribution):
    item = fixture(part, i, pilot)
    plan, choice, views = O.approach(item, b)
    receipt = digest(canonical(plan))
    read = None
    payload = None
    if choice and item.label == "pick":
        run = I.launch(item, choice.release)
        obs = follow(run, item.seed)
        eyes = views[0]["cameras"]
        depth = I.expose(run.sim, obs.window, eyes, item.seed, item.style)
        read = O.measure(
            run, obs, eyes, depth, obs.force_n is not None and magnitude(item.seed) > 0
        )
        payload = (item, choice, views, run, obs, eyes, depth)
    sensor = read or {}
    point = plan["marker_mm"]
    review = freeze(
        point,
        plan["selection"],
        sensor.get("jaw"),
        sensor.get("view"),
        limits,
        distribution,
    )
    seal = digest(canonical(review))
    # Outcome lookup begins only after the complete decision record is frozen.
    if read:
        label(item, choice, run, obs, read, point)
    row = dict(
        index=i,
        scene=asdict(item),
        plan=plan,
        receipt=receipt,
        review=review,
        seal=seal,
        measurements={BLIND: read},
    )
    return row, payload


def vector(row, part, pilot, limits, distribution):
    item = fixture(part, row["index"], pilot)
    read = row["measurements"][BLIND]
    sensor = read or {}
    plan = row["plan"]
    point = O.marker(item.seed)
    proposed = plan["command"] is not None
    if (
        row["scene"] != asdict(item)
        or row["receipt"] != digest(canonical(plan))
        or point.tolist() != plan["marker_mm"]
        or (plan["selection"] is not None) != proposed
        or proposed != plan["grip"]["proposed"]
        or set(row["measurements"]) != {BLIND}
        or (read is not None) != (proposed and item.label == "pick")
        or row["seal"] != digest(canonical(row["review"]))
        or row["review"]
        != freeze(
            plan["marker_mm"],
            plan["selection"],
            sensor.get("jaw"),
            sensor.get("view"),
            limits,
            distribution,
        )
    ):
        raise ValueError("changed start or blinded review")
    if read:
        O.validate_sensor(read, point)
        continued = bool(
            read["phase"] == "verified"
            and read["ledger"] == "verified"
            and (not read["unintended_contact"] or read["added_contact"] is not None)
        )
        if read["force_n"] != (force(item.seed) if continued else None) or (
            read["applied"] != (continued and magnitude(item.seed) > 0)
        ):
            raise ValueError("changed disturbance")
    flags = O.events(row, BLIND)
    return np.array([flags[k] for k in O.EVENTS], np.uint8)


def repository(folder, part, b, pilot):
    def check(arrays, n):
        y = arrays["events"]
        if (
            set(arrays) != {"events"}
            or y.dtype != np.uint8
            or y.max() > 1
            or y.shape != (n, len(O.EVENTS))
        ):
            raise ValueError("invalid blind incident array")

    prior = O.repository(folder, part, b, pilot)
    recipe = dict(
        format="receiving-mixture-study-v1",
        scope="synthetic",
        approval=False,
        part=part,
        pilot=pilot,
        groups=12 if pilot else SIZES[part],
        chunk=3 if pilot else 6,
        events=list(O.EVENTS),
        prior=prior.key,
        profile=R.PROFILE,
        residuals=M.RESIDUALS,
        trial=digest(Path(__file__).read_bytes()),
        sources={
            m.__name__: digest(Path(m.__file__).read_bytes()) for m in (W, M, R, S, S.C)
        },
    )
    return Archive(folder / part, recipe, check)


def load(folder, part, b, pilot, limits, distribution):
    src = repository(folder, part, b, pilot)
    rows = []
    for i, (row, arrays) in enumerate(src.read()):
        if row["index"] != i or not np.array_equal(
            arrays["events"], vector(row, part, pilot, limits, distribution)
        ):
            raise ValueError("different mixed-force event ledger")
        rows.append(row)
    return rows, src.inventory()[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    O.arguments(p)
    p.add_argument("parts", nargs="+", choices=tuple(SIZES))
    a = p.parse_args()
    cv.setNumThreads(1)
    b = O.E.Readers.load()
    limits = R.issued()
    distribution = M.Empirical.issued()

    def generate(i):
        row, _ = evaluate(part, i, b, a.pilot, limits, distribution)
        return row, dict(events=vector(row, part, a.pilot, limits, distribution))

    for part in a.parts:
        src = repository(a.root, part, b, a.pilot)
        key = src.publish(
            generate,
            verify=a.verify,
            progress=lambda n, t: print(
                part, n, src.recipe["groups"], round(t, 1), flush=True
            ),
        )
        rows, current = load(a.root, part, b, a.pilot, limits, distribution)
        if current != key:
            raise ValueError("changed mixed-force archive")
        print(part, key, len(rows), flush=True)


if __name__ == "__main__":
    main()
