"""Hold out new simulated tasks, with all camera decisions frozen before lift."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2 as cv
import numpy as np
from active_grasp import calibrate
from arm_futures import bias, command_trial as T, continuous as P, learn, trial
from rover_replay.records import canonical, digest, natural
from study_io.blocks import Archive

from . import estimate as E, projection as D, reader as R

START = 1288100000
PILOT = 1288120000
ABSTAIN = ("point", "strict")
EXTRA = tuple(k for k in R.MODES if k != "analytic")
METHODS = (*P.METHODS, *EXTRA, *ABSTAIN)


def fixture(part, index, pilot=False):
    natural(index, 0, (12 if pilot else T.SIZES[part]) - 1)
    seed = (PILOT if pilot else START) + 1000 * list(T.SIZES).index(part) + index
    return replace(T.fixture(part, index, pilot), seed=seed)


@dataclass(frozen=True)
class Readers:
    short: E.Readers
    original: P.Models
    state: bias.Corrector

    @classmethod
    def load(cls):
        cv.setNumThreads(1)
        learn.configure()
        short = E.Readers.load()
        original = P.Models.read(E.WEIGHTS, short, False)
        fitted, _, key = bias.load(E.WEIGHTS, short.key)
        if key != E.PROFILE:
            raise ValueError("changed release calibration")
        return cls(short, original, fitted["state"])


def frozen(views, q, readers):
    """No feedback, simulator, status, scene ID or measured outcome enters."""
    scene = E.observe(*views, readers)
    choices = {}
    if scene.bank:
        choices = {k: R.choose(scene, q, readers.model, k) for k in R.MODES}
    records = {
        k: {
            **v.record(),
            "landing": list(v.release.landing.offset_m),
            "turn": v.release.landing.turn_rad,
        }
        for k, v in choices.items()
    }
    return scene, choices, records, digest(canonical(records))


def parity(scene, marks, reference, readers, views, q):
    """Independent verification of the camera-only path after command choice."""
    plan = reference.plan
    if (
        digest(canonical(views[0])) != reference.row["capture"]
        or scene.source != plan.source
        or scene.bank != plan.bank
        or not np.array_equal(scene.state, plan.state)
        or not np.array_equal(scene.actions, plan.actions)
    ):
        raise ValueError("changed observation, grip or fallback bank")
    if not plan.bank:
        return
    check = P.envelope(plan, reference.camera, readers.short)
    if (
        (check is not None) != bool(scene.poses)
        or check is not None
        and (
            check.poses != scene.poses
            or not np.array_equal(check.obstacles, scene.obstacles)
        )
    ):
        raise ValueError("changed release evidence")
    # The state-only model has no history inputs. Use zeros only for this
    # parity check against the original joint API requiring a full record.
    history = np.zeros(T.C.HISTORY, np.float32)
    obs = P.lift(plan, history)
    exact = P.choose("analytic", plan, obs, q, readers.original, check)
    candidate = marks["analytic"]
    expected = readers.state.predict(obs)
    if (
        exact.release != candidate.release
        or candidate.fallback != exact.info["fallback"]
        or candidate.checked != exact.info["checked"]
        or candidate.fraction != exact.info["fraction"]
        or not np.allclose(
            marks["state"].correction_mm, expected.offset_mm[0], rtol=0, atol=1e-8
        )
        or abs(marks["state"].radius_mm - expected.radius_mm[0]) > 1e-8
    ):
        raise ValueError("different geometric release or state estimate")
    if reference.row["status"] == "selected":
        i = reference.row["choices"]["analytic"]["index"]
        if reference.bank[i] != candidate.release:
            raise ValueError("different choice at departure")


def extend(item, reference, choices):
    """Reuse identical commands, simulating any distinct offset after selection."""
    bank = list(reference.bank)
    extra, indices = [], {}
    ref = reference.row
    if ref["status"] == "selected":
        for k, d in choices.items():
            release = d.release
            if release not in bank:
                result, witness = trial.launch(item, release)
                if result.get("inputs") and canonical(
                    trial.prefix(result)
                ) != canonical(reference.prefix):
                    raise ValueError("new command changed the observed lift")
                outcome = trial.outcome(
                    release, result, witness, ref["rollouts"][0]["visible"]
                )
                outcome["error_mm"] = (
                    float(
                        np.linalg.norm(
                            np.subtract(outcome["xy_mm"], ref["goal_local_mm"])
                        )
                    )
                    if outcome["verified"]
                    else None
                )
                bank.append(release)
                extra.append(outcome)
            indices[k] = bank.index(release)
    return bank, extra, indices


def run(i, item, readers):
    views = calibrate.unpack(item)
    q = T.marker(item.seed)
    scene, choices, records, receipt = frozen(views, q, readers.short)
    reference = T.execute(i, item, readers.short, readers.original)
    parity(scene, choices, reference, readers, views, q)
    bank, extra, indices = extend(item, reference, choices)
    row = dict(
        index=i,
        reference=reference.row,
        observed=records,
        receipt=receipt,
        indices=indices,
        additional=extra,
    )
    return row, (scene, choices, bank, reference)


def all_results(row):
    return row["reference"]["rollouts"] + row["additional"]


def withheld(row, name):
    if name not in ABSTAIN or not row["observed"]:
        return False
    estimate = row["observed"]["projected"]
    margin = estimate["radius_mm"] if name == "strict" else 0.0
    return estimate["error_mm"] + margin > R.TOLERANCE_MM


def applied(row, name):
    """Present one decision to the original event scorer. Retain every failure."""
    raw = row["reference"]
    if withheld(row, name):
        return dict(status="held"), name
    if name in P.METHODS or raw["status"] != "selected":
        return raw, name
    mode = "projected" if name in ABSTAIN else name
    return dict(
        status="selected",
        choices={mode: dict(index=row["indices"][mode])},
        rollouts=all_results(row),
    ), mode


def result(row, name):
    return T.outcome(*applied(row, name))


def validate(row):
    ref = row["reference"]
    T.validate_row(ref)
    choices = row["observed"]
    indices = row["indices"]
    if (
        row["receipt"] != digest(canonical(choices))
        or ref["index"] != row["index"]
        or set(choices) != (set(R.MODES) if ref["proposal"]["proposed"] else set())
        or set(indices) != (set(R.MODES) if ref["status"] == "selected" else set())
        or ref["status"] != "selected"
        and row["additional"]
    ):
        raise ValueError("changed pre-lift decision")
    if ref["status"] != "selected":
        return
    values = all_results(row)
    available = set(range(len(ref["rollouts"]))) | set(indices.values())
    if (
        available != set(range(len(values)))
        or indices["analytic"] != ref["choices"]["analytic"]["index"]
        or len({(tuple(v["landing"]), v["turn"]) for v in values}) != len(values)
    ):
        raise ValueError("missing or duplicated physical command")
    for k, v in choices.items():
        y = values[indices[k]]
        expected = ref["goal_local_mm"]
        if (
            y["landing"] != v["landing"]
            or y["turn"] != v["turn"]
            or y["turn"] != values[0]["turn"]
            or np.linalg.norm(y["landing"]) > 0.020001
            or not np.allclose(
                np.array(ref["axes"]) @ y["landing"] * 1000,
                v["chosen_mm"],
                atol=1e-8,
                rtol=0,
            )
            or abs(
                np.linalg.norm(np.subtract(expected, v["expected_mm"])) - v["error_mm"]
            )
            > 1e-8
            or v["route"] == "projection"
            and not 1 <= v["rechecked"] <= D.MAX_CHECKS
            or (v["radius_mm"] is not None) != (k in ("state", "projected"))
        ):
            raise ValueError("changed projected choice")
    for y in row["additional"]:
        if (
            y["mechanical"] != (y["witness"] is not None)
            or y["mechanical"]
            and not y["departed"]
            or y["unintended_contact"]
            != (
                y["obstacle_hit"] is not None
                or y["reason"] in ("pad_hit_table", "pad_hit_other_part")
            )
            or any(
                y["verified"] != (y[k] is not None)
                for k in ("trajectory", "error_mm", "xy_mm")
            )
            or y["verified"]
            and (
                not y["visible"]
                or not y["mechanical"]
                or y["lost"]
                or y["unintended_contact"]
                or abs(
                    np.linalg.norm(np.subtract(y["xy_mm"], ref["goal_local_mm"]))
                    - y["error_mm"]
                )
                > 1e-8
            )
        ):
            raise ValueError("invalid additional witness")


def vector(row):
    validate(row)
    return np.array(
        [
            [v[k] for k in T.EVENTS]
            for v in (T.events(*applied(row, name)) for name in METHODS)
        ],
        dtype=np.uint8,
    )


def generate(part, i, b, pilot):
    row, _ = run(i, fixture(part, i, pilot), b)
    return row, dict(events=vector(row))


def check(arrays, n):
    y = arrays["events"]
    if (
        set(arrays) != {"events"}
        or y.shape != (n, len(METHODS), len(T.EVENTS))
        or y.dtype != np.uint8
        or y.max() > 1
    ):
        raise ValueError("invalid measured events")


def repository(root, part, b, pilot):
    config = T.repository(root, part, b.short, b.original, pilot).recipe
    recipe = dict(
        format="camera-only-releases-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        part=part,
        groups=config["groups"],
        chunk=config["chunk"],
        baseline=config,
        methods=list(METHODS),
        profile=E.PROFILE,
        trial=digest(Path(__file__).read_bytes()),
        sources={x.__name__: digest(Path(x.__file__).read_bytes()) for x in (E, R, D)},
    )
    return Archive(root / part, recipe, check)


def load(root, part, b, pilot):
    src = repository(root, part, b, pilot)
    rows = []
    for i, (row, arrays) in enumerate(src.read()):
        if row["reference"]["scene"] != asdict(
            fixture(part, i, pilot)
        ) or not np.array_equal(arrays["events"], vector(row)):
            raise ValueError("changed measured request")
        rows.append(row)
    return rows, src.inventory()[1]


def arguments(p):
    p.add_argument("root", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("parts", nargs="+", choices=tuple(T.SIZES))
    a = p.parse_args()
    b = Readers.load()
    for part in a.parts:
        archive = repository(a.root, part, b, a.pilot)
        key = archive.publish(
            lambda i: generate(part, i, b, a.pilot),
            verify=a.verify,
            progress=lambda n, t: print(
                part, n, archive.recipe["groups"], round(t, 1), flush=True
            ),
        )
        rows, identity = load(a.root, part, b, a.pilot)
        if identity != key:
            raise ValueError("changed release archive")
        print(part, key, len(rows), flush=True)


if __name__ == "__main__":
    main()
