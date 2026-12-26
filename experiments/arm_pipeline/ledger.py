"""Retain all pre-motion holds, physical results and post-release refusals."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import cv2 as cv
import numpy as np
from optical_release import reader as O
from pair_runtime import search as fusion
from rover_replay.records import canonical, digest, parse
from study_io.blocks import Archive

from . import planner as P, reader as R, trial as L

T = L.T
TESTS = ("jaw", "paired", *L.CASES)
EVENTS = (*T.O.EVENTS, "initial_5", "added_contact", "changed")
STATES = T.reporting.STATES


def validate_plan(plan):
    actions, choices = plan["actions"], plan["choices"]
    fixed, turn, contact, combined = (choices[k] for k in P.POLICIES)
    if (
        set(choices) != set(P.POLICIES)
        or set(actions) != set(choices.values()) - {None}
        or any(k != digest(canonical(v["command"])) for k, v in actions.items())
        or plan["grip"]["proposed"] != (fixed is not None)
        or (turn is None) != (fixed is None)
        or fixed is not None
        and contact != fixed
        or combined != (turn if fixed is not None else contact)
        or contact != fixed
        and plan["grip"]["outcome"] not in P.G.RECONSIDER
        or (plan["reconsidered"] is not None)
        != (plan["grip"]["outcome"] in P.G.RECONSIDER)
    ):
        raise ValueError("different action routing")
    if turn != fixed:
        before, after = actions[fixed], actions[turn]
        a, b = before["command"], after["command"]
        if (
            before["error_mm"] <= P.W.MM
            or after["error_mm"] > P.W.MM
            or a["pick"] != b["pick"]
            or a["turn"] == b["turn"]
            or b["turn"] not in P.W.COARSE
        ):
            raise ValueError("changed grip or unauthorized wrist turn")


def check_observation(answer, point, jaw):
    decision = answer["decision"]
    if answer["solves"] != int(decision["reason"] == "accepted"):
        raise ValueError("invalid terminal solve")
    if not answer["solves"]:
        if decision["state"] != "withheld":
            raise ValueError("unapproved terminal observation")
        return
    frame = answer["frames"][decision["frame"]]
    status = T.O.D.classify(frame["pose"], point, frame["optical_radius_mm"])
    if (
        frame["arm"]["reason"] != "consistent"
        or decision["state"] != T.reporting.require_jaw(status, jaw)
        or decision["radius_mm"] != frame["optical_radius_mm"]
        or frame["distance_mm"]
        != (T.O.D.distance(frame["pose"], point) if frame["pose"] is not None else None)
    ):
        raise ValueError("different final uncertainty or state")


def validate_result(v, action, point, seed):
    raw = v["raw"]
    T.O.validate_sensor(raw, point)
    continued = (
        raw["phase"] == "verified"
        and raw["ledger"] == "verified"
        and (not raw["unintended_contact"] or raw["added_contact"] is not None)
    )
    observed = v["observed"]
    before = v["before_xy_mm"]
    error = (
        None
        if before is None
        else float(
            np.linalg.norm(
                np.subtract(before, np.asarray(action["command"]["axes"]) @ point)
            )
        )
    )
    if (
        (before is not None) != raw["verified"]
        or error != v["before_error_mm"]
        or v["lock"] != digest(canonical(observed))
        or set(observed) != (set(L.CASES) if raw["view"] else set())
        or raw["force_n"] != (T.G.prior.force(seed) if continued else None)
        or raw["applied"] != bool(continued and T.G.prior.magnitude(seed) > 0)
    ):
        raise ValueError("changed terminal physical record")
    for condition, entry in observed.items():
        receipt = entry["sensor"]
        if receipt["transforms"] != raw["calibration"] or (
            receipt["depth"] != raw["depth"]
        ) != (condition == "moved"):
            raise ValueError("different measured camera input")
        check_observation(entry["answer"], point, raw["jaw"])


def outcomes(row, method, profile):
    plan = row["plan"]
    key = plan["choices"][method]
    trial = row["results"].get(key)
    raw = trial["raw"] if trial else None
    flags = T.O.events(dict(plan=dict(command=key), measurements=dict(raw=raw)), "raw")
    error = trial["before_error_mm"] if trial else None
    flags.update(
        initial_5=error is not None and error <= 5.0,
        added_contact=bool(raw and raw["added_contact"]),
        changed=key != plan["choices"]["fixed"],
    )
    states = dict.fromkeys(TESTS, "withheld")
    if trial and raw["view"] is not None:
        jaw = raw["jaw"]
        states["jaw"] = T.reporting.require_jaw("confirmed", jaw)
        optical = O.diagnose(plan["marker_mm"], raw["view"], jaw, profile)
        states["paired"] = T.reporting.require_jaw(optical["optical_interval"], jaw)
        for case in L.CASES:
            states[case] = trial["observed"][case]["answer"]["decision"]["state"]
    return flags, states


def vector(row, part, pilot, env):
    item = L.fixture(part, row["index"], pilot)
    plan, data = row["plan"], row["results"]
    validate_plan(plan)
    if (
        row["scene"] != asdict(item)
        or row["planning_sha256"] != digest(canonical(plan))
        or plan["marker_mm"] != T.O.marker(item.seed).tolist()
        or set(data) != (set(plan["actions"]) if item.label == "pick" else set())
    ):
        raise ValueError("changed request or missing action")
    prefixes = {
        data[k]["raw"]["prefix"]
        for key in ("fixed", "turn")
        if (k := plan["choices"][key]) in data and data[k]["raw"]["prefix"]
    }
    if len(prefixes) > 1:
        raise ValueError("changed departure history on the same pickup")
    for k, v in data.items():
        validate_result(v, plan["actions"][k], plan["marker_mm"], item.seed)
    pairs = [outcomes(row, m, env.models.profile.optical) for m in P.POLICIES]
    return dict(
        events=np.array([[r[k] for k in EVENTS] for r, _ in pairs], np.uint8),
        states=np.array(
            [[STATES.index(r[k]) for k in TESTS] for _, r in pairs], np.uint8
        ),
    )


def repository(root, part, pilot, env):
    recipe = dict(
        format="arm-pipeline-results-v1",
        scope="synthetic",
        approval=False,
        part=part,
        pilot=pilot,
        groups=12 if pilot else L.SIZES[part],
        first=L.fixture(part, 0, pilot).seed,
        chunk=4 if pilot else 8,
        policies=list(P.POLICIES),
        tests=list(TESTS),
        states=list(STATES),
        events=list(EVENTS),
        model=env.models.model_sha256,
        camera=env.models.prior.key,
        profile=O.PROFILE,
        code=T.G.code(
            L,
            P,
            P.W,
            P.G,
            R,
            R.S,
            R.D,
            T,
            T.F,
            T.G.rays,
            T.G.prior,
            T.single,
            T.O,
            T.O.I,
            T.Y,
            T.O.D,
            T.O.refine,
            fusion,
            fusion.P,
            fusion.B,
        ),
        generator=digest(Path(__file__).read_bytes()),
        numpy=np.__version__,
        opencv=cv.__version__,
        mujoco=T.O.mujoco.mj_versionString(),
    )

    def validate(arrays, n):
        if set(arrays) != {"states", "events"}:
            raise ValueError("unexpected event fields")
        for key, labels, maximum in (
            ("events", EVENTS, 1),
            ("states", TESTS, len(STATES) - 1),
        ):
            values = arrays[key]
            if (
                values.dtype != np.uint8
                or values.shape != (n, len(P.POLICIES), len(labels))
                or values.max() > maximum
            ):
                raise ValueError("invalid arm outcome array")

    return Archive(root / part, recipe, validate)


def clock_path(folder, i):
    return folder / "timing" / f"{i:04d}.json"


def load(root, part, pilot, env):
    db = repository(root, part, pilot, env)
    rows, records = [], []
    for i, (row, arrays) in enumerate(db.read()):
        expected = vector(row, part, pilot, env)
        if i != row["index"] or any(
            not np.array_equal(v, arrays[k]) for k, v in expected.items()
        ):
            raise ValueError("wrong archived arm outcome")
        entry = parse(clock_path(db.folder, i).read_bytes())
        if entry["receipt"] != digest(canonical(row)):
            raise ValueError("different timed arm request")
        rows.append(row)
        records.append(entry)
    return rows, records, db.inventory()[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    T.O.arguments(p)
    p.add_argument("parts", nargs="+", choices=tuple(L.SIZES))
    a = p.parse_args()
    cv.setNumThreads(1)
    env = L.Context.load()
    # Warm up all reached paths outside the new test requests.
    for i in range(12):
        _, times, _ = L.evaluate("matched", i, env, True)
        if times["results"]:
            break

    def generate(i):
        row, times, _ = L.evaluate(part, i, env, a.pilot)
        arrays = vector(row, part, a.pilot, env)
        path = clock_path(db.folder, i)
        if not a.verify and not path.exists():
            entry = dict(receipt=digest(canonical(row)), **times)
            O.save(path, canonical(entry) + b"\n", False)
        return row, arrays

    for part in a.parts:
        db = repository(a.root, part, a.pilot, env)
        expected = db.publish(
            generate,
            verify=a.verify,
            progress=lambda n, t: print(
                part, n, db.recipe["groups"], round(t, 1), flush=True
            ),
        )
        rows, _, actual = load(a.root, part, a.pilot, env)
        if expected != actual:
            raise ValueError("changed arm archive")
        print(part, len(rows), actual)


if __name__ == "__main__":
    main()
