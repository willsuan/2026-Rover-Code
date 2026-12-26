"""Paired physical trials from a shared lift with one continuous marker."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2 as cv
import mujoco
import numpy as np

from active_grasp import archive as A, calibrate
from grasp_revisit import recording as R, trial as T
from rover_replay.records import canonical, digest, natural
from study_io.blocks import Archive
from . import candidates as C, continuous as P, learn, trial

SIZES = dict(matched=192, appearance=192, negative=72)
EVENTS = (
    "holds",
    "wrong_tool",
    "mechanical_refusal",
    "verified",
    "unintended_contact",
    "lost",
    "other_failure",
    "within_5",
    "within_10",
)


def fixture(part, i, pilot):
    natural(i, 0, (12 if pilot else SIZES[part]) - 1)
    start = 1286120000 if pilot else 1286100000
    return replace(
        trial.fixture(part, i, pilot), seed=start + 1000 * list(SIZES).index(part) + i
    )


def marker(seed):
    rng = np.random.default_rng([seed, 720651])
    angle = rng.uniform(-np.pi, np.pi)
    return 12.0 * np.sqrt(rng.random()) * np.array([np.cos(angle), np.sin(angle)])


def visible(item, plan):
    grip = plan.source.choice.pick.chosen
    _, mask = T.scene.sequence(
        item.seed,
        item.label,
        item.style,
        look=T.head_data.LOOKS[grip.index],
        sample=1 + grip.index * 8,
        count=1,
        barriers=item.obstacles(),
    )
    return bool(mask.hit(grip.pixel))


def metadata(option):
    d = option.release
    return dict(
        landing=list(d.landing.offset_m), turn=d.landing.turn_rad, **option.info
    )


def actions(plan, camera, history, q, b, models):
    """A small, observation-only boundary before the independent evaluator."""
    obs = P.lift(plan, history)
    evidence = P.envelope(plan, camera, b)
    options = {}
    unique = []
    for method in P.METHODS:
        choice = P.choose(method, plan, obs, q, models, evidence)
        d = choice.release
        if (
            not d.proposed
            or not d.landing.allowed
            or d.choice != plan.source.choice
            or d.landing.turn_rad != plan.source.landing.turn_rad
            or d.frames != plan.source.frames
        ):
            raise ValueError("changed grasp or release heading")
        if d not in unique:
            unique.append(d)
        options[method] = dict(index=unique.index(d), **metadata(choice))
    return options, unique, P.center(obs)


def freeze(plan, camera, prefix, q, b, models):
    if not prefix:
        return {}, [plan.source], None, None
    history = C.telemetry(prefix)
    selected, bank, center = actions(plan, camera, history, q, b, models)
    if bank[0] != plan.source:
        raise ValueError("different common option")
    return selected, bank, center, history


@dataclass(frozen=True)
class Run:
    row: dict
    camera: tuple
    plan: C.Proposal
    prefix: list
    bank: list


def execute(index, item, b, models):
    camera = calibrate.unpack(item)
    plan = C.propose(*camera, b)
    command = plan.source
    q = marker(item.seed)
    base = dict(
        index=index,
        scene=asdict(item),
        marker_mm=q.tolist(),
        capture=digest(canonical(camera[0])),
        proposal=R.describe(command),
        fixed_options=len(plan.bank),
    )
    if not command.proposed or item.label != "pick":
        status = "held" if not command.proposed else "wrong_tool"
        return Run(
            dict(**base, status=status, rollouts=[], choices={}), camera, plan, [], []
        )

    # Simulate a common lift. Only the time-limited actuator history can
    # enter the selectors. Even the original terminal result stays private.
    first, witness = trial.launch(item, command)
    prefix = trial.prefix(first)
    choices, bank, center, history = freeze(plan, camera, prefix, q, b, models)
    receipt = digest(canonical(choices))
    # Only the independent evaluator may inspect visible masks and futures.
    label = visible(item, plan)
    local = C.axes(command) @ q
    rollouts = []
    for j, d in enumerate(bank):
        if j:
            result, audit = trial.launch(item, d)
            if result.get("inputs") and canonical(trial.prefix(result)) != canonical(
                prefix
            ):
                raise ValueError("a new release changed the prior lift")
        else:
            result, audit = first, witness
        y = trial.outcome(d, result, audit, label)
        y["error_mm"] = (
            float(np.linalg.norm(y["xy_mm"] - local)) if y["verified"] else None
        )
        rollouts.append(y)
    row = dict(
        **base,
        status="selected" if prefix else "interrupted",
        choices=choices,
        receipt=receipt,
        rollouts=rollouts,
        prefix=digest(canonical(prefix)) if prefix else None,
        goal_local_mm=local.tolist(),
        center_mm=center.tolist() if center is not None else None,
        history=history.tolist() if history is not None else None,
        axes=C.axes(command).tolist(),
    )
    return Run(row, camera, plan, prefix, bank)


def outcome(row, key):
    if row["status"] == "selected":
        return row["rollouts"][row["choices"][key]["index"]]
    if row["status"] == "interrupted":
        return row["rollouts"][0]
    return None


def events(row, key):
    record = dict.fromkeys(EVENTS, False)
    v = outcome(row, key)
    if v is None:
        record["holds"] = row["status"] == "held"
        record["wrong_tool"] = row["status"] == "wrong_tool"
    else:
        for field in ("verified", "unintended_contact", "lost"):
            record[field] = v[field]
        record["mechanical_refusal"] = not v["mechanical"]
        record["other_failure"] = not any(record.values())
        for mm in (5, 10):
            record[f"within_{mm}"] = v["verified"] and v["error_mm"] <= mm
    return record


def validate_row(row):
    status = row["status"]
    values = row["rollouts"]
    observed = row["proposal"]["proposed"]
    choices = row["choices"]
    if (
        status not in ("held", "wrong_tool", "selected", "interrupted")
        or row["marker_mm"] != marker(row["scene"]["seed"]).tolist()
        or observed != (status != "held")
        or observed != (row["fixed_options"] > 0)
        or (status == "wrong_tool") != (observed and row["scene"]["label"] != "pick")
        or bool(values) != (status in ("selected", "interrupted"))
        or set(choices) != (set(P.METHODS) if status == "selected" else set())
    ):
        raise ValueError("incomplete continuous actions")
    if not values:
        return
    if (
        row["receipt"] != digest(canonical(choices))
        or (status == "interrupted" and (len(values) != 1 or row["prefix"] is not None))
        or not np.allclose(
            np.array(row["axes"]) @ np.array(row["axes"]).T,
            np.eye(2),
            rtol=0,
            atol=1e-10,
        )
        or not np.allclose(
            np.array(row["axes"]) @ row["marker_mm"],
            row["goal_local_mm"],
            rtol=0,
            atol=1e-10,
        )
    ):
        raise ValueError("different release request")
    for v in values:
        if (
            v["mechanical"] != (v["witness"] is not None)
            or v["mechanical"]
            and v["departed"] != (status == "selected")
            or v["unintended_contact"]
            != (
                v["obstacle_hit"] is not None
                or v["reason"] in ("pad_hit_table", "pad_hit_other_part")
            )
            or any(
                v["verified"] != (v[k] is not None)
                for k in ("xy_mm", "error_mm", "trajectory")
            )
            or v["verified"]
            and (
                not v["mechanical"]
                or not v["visible"]
                or v["lost"]
                or v["unintended_contact"]
            )
            or v["turn"] != values[0]["turn"]
            or np.linalg.norm(v["landing"]) > 0.020001
        ):
            raise ValueError("inconsistent delivery witness")
        if v["verified"]:
            error = np.linalg.norm(np.subtract(v["xy_mm"], row["goal_local_mm"]))
            if abs(error - v["error_mm"]) > 1e-8:
                raise ValueError("incorrect terminal distance")
    if status == "selected":
        if (
            not row["prefix"]
            or np.shape(row["history"]) != C.HISTORY
            or {v["index"] for v in choices.values()} != set(range(len(values)))
            or choices["first"]["index"] != 0
        ):
            raise ValueError("incomplete choices")
        for k, d in choices.items():
            v = values[d["index"]]
            if v["landing"] != d["landing"] or v["turn"] != d["turn"]:
                raise ValueError("different motion for the same command")
            if k in P.FLEXIBLE:
                if (
                    d["checked"] not in range(len(P.STEPS) + 1)
                    or (d["checked"] == 0) != (d["request_mm"] is None)
                    or d["fraction"] not in (0.0, *P.STEPS)
                    or d["fallback"] != choices["bank"]["slot"]
                    or not d["fraction"]
                    and d["index"] != choices["bank"]["index"]
                    or d["fraction"]
                    and d["checked"] != P.STEPS.index(d["fraction"]) + 1
                ):
                    raise ValueError("inconsistent geometric screen")
                if d["request_mm"] is not None:
                    target = np.array(d["request_mm"])
                    start = np.array(choices["bank"]["landing"])
                    world = target @ row["axes"] / 1000
                    predicted = start + d["fraction"] * (world - start)
                    if np.linalg.norm(target) > P.RADIUS_MM + 1e-8 or not np.allclose(
                        predicted, d["landing"], atol=1e-10, rtol=0
                    ):
                        raise ValueError("different screened landing")
            elif not 0 <= d["slot"] < row["fixed_options"]:
                raise ValueError("unknown template")


def vector(row):
    validate_row(row)
    return np.array(
        [
            [record[k] for k in EVENTS]
            for record in (events(row, key) for key in P.METHODS)
        ],
        dtype=np.uint8,
    )


def generate(index, item, b, models):
    row = execute(index, item, b, models).row
    return row, dict(events=vector(row))


def validate(arrays, n):
    y = arrays["events"]
    if (
        set(arrays) != {"events"}
        or y.shape != (n, len(P.METHODS), len(EVENTS))
        or y.dtype != np.uint8
        or y.max() > 1
    ):
        raise ValueError("invalid continuous trials")


def repository(root, part, b, models, pilot):
    recipe = dict(
        format="continuous-release-trials-v1",
        scope="synthetic",
        pilot=pilot,
        part=part,
        groups=12 if pilot else SIZES[part],
        chunk=3 if pilot else 8,
        methods=list(P.METHODS),
        events=list(EVENTS),
        prior=A.code(),
        calibration=b.key,
        models=models.key,
        experiment=digest(Path(__file__).read_bytes()),
        planner=digest(Path(P.__file__).read_bytes()),
        profile=A.previous.PROFILE.sha256,
        numpy=np.__version__,
        opencv=cv.__version__,
        mujoco=mujoco.mj_versionString(),
    )
    return Archive(root / part, recipe, validate)


def load(root, part, b, models, pilot):
    source = repository(root, part, b, models, pilot)
    rows = []
    for i, (row, data) in enumerate(source.read()):
        if row["scene"] != asdict(fixture(part, i, pilot)) or not np.array_equal(
            vector(row), data["events"]
        ):
            raise ValueError("changed trial or request")
        rows.append(row)
    if len({r["capture"] for r in rows}) != len(rows):
        raise ValueError("duplicate capture")
    return rows, source.inventory()[1]


def read(a):
    learn.configure()
    b = trial.readers(a)
    cv.setNumThreads(0)
    return b, P.Models.read(a.policies, b, a.pilot)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    trial.arguments(p)
    p.add_argument("policies", type=Path)
    p.add_argument("parts", nargs="+", choices=tuple(SIZES))
    a = p.parse_args()
    b, models = read(a)
    for part in a.parts:
        src = repository(a.root, part, b, models, a.pilot)
        receipt = src.publish(
            lambda i: generate(i, fixture(part, i, a.pilot), b, models),
            verify=a.verify,
            progress=lambda n, t: print(
                part, n, src.recipe["groups"], round(t, 1), flush=True
            ),
        )
        rows, version = load(a.root, part, b, models, a.pilot)
        if receipt != version:
            raise ValueError("changed trial archive")
        print(
            part, receipt, len(rows), sum(len(v["rollouts"]) for v in rows), flush=True
        )


if __name__ == "__main__":
    main()
