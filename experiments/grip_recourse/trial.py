"""Freeze camera decisions, then check each distinct command in free-load physics."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import io
from pathlib import Path

import cv2 as cv
import mujoco
import numpy as np
from active_grasp import archive as A, calibrate
from arm_direct import estimate, projection, reader as release
from arm_futures import trial as T
from grasp_revisit import trial as simulation
from near_surface import archive as texture
from rover_replay.records import canonical, digest, natural
from study_io.blocks import Archive

from . import reader as R

SIZES = dict(matched=192, appearance=192, negative=72, small=144)
EVENTS = (
    "holds",
    "wrong_tool",
    "mechanical_refusal",
    "mechanical",
    "verified",
    "unintended_contact",
    "lost",
    "other_failure",
    "within_5",
    "within_10",
)
START = 1289100000
PILOT = 1289120000


def fixture(part, i, pilot=False):
    natural(i, 0, (12 if pilot else SIZES[part]) - 1)
    seed = (PILOT if pilot else START) + 1000 * list(SIZES).index(part) + i
    item = (
        A.fixture("small0", i, pilot) if part == "small" else T.fixture(part, i, pilot)
    )
    return replace(item, seed=seed)


def marker(seed):
    rng = np.random.default_rng([seed, 41165])
    theta = rng.uniform(-np.pi, np.pi)
    return 12 * np.sqrt(rng.random()) * np.array([np.cos(theta), np.sin(theta)])


def conditions(part):
    return ("nominal", "pattern") if part == "small" else ("nominal",)


def cameras(item, part):
    spec, rgb, z = calibrate.unpack(item)
    pairs = {"nominal": (spec, rgb, z)}
    if "pattern" in conditions(part):
        changed = texture.pattern(rgb, item.seed)
        blob = io.BytesIO()
        np.savez(blob, rgb=changed, depth=z)
        pairs["pattern"] = (dict(spec, sha256=digest(blob.getvalue())), changed, z)
    return pairs


def command(d):
    return dict(
        pick=asdict(d.choice.pick),
        landing=list(d.landing.offset_m),
        turn=d.landing.turn_rad,
        axes=R.C.axes(d).tolist(),
    )


def freeze(pairs, readers, point):
    """No scene identifier, simulator, visibility or label enters the selection."""
    observed = {}
    decisions = {}
    for key, views in pairs.items():
        plan = R.review(views, readers, point)
        calls = plan.commands()
        records = {k: command(v) if v.proposed else None for k, v in calls.items()}
        observed[key] = dict(
            capture=digest(canonical(views[0])), plan=plan.record(), commands=records
        )
        decisions[key] = calls
    return observed, decisions, digest(canonical(observed))


def execute(item, decisions, point):
    """Identical commands share physics. Different grips each start from rest."""
    results = {}
    masks = {}
    if item.label != "pick":
        return results
    for calls in decisions.values():
        for d in calls.values():
            if not d.proposed:
                continue
            key = digest(canonical(command(d)))
            if key in results:
                continue
            reading = d.choice.pick.chosen
            j = reading.index
            if j not in masks:
                _, masks[j] = simulation.scene.sequence(
                    item.seed,
                    item.label,
                    item.style,
                    look=simulation.head_data.LOOKS[j],
                    sample=1 + j * 8,
                    count=1,
                    barriers=item.obstacles(),
                )
            visible = bool(masks[j].hit(reading.pixel))
            trial, witness = T.launch(item, d)
            outcome = T.outcome(d, trial, witness, visible)
            xy = outcome["xy_mm"]
            outcome.update(
                phase=witness["phase"] if witness else None,
                physical=trial["outcome"],
                error_mm=float(np.linalg.norm(np.subtract(xy, R.C.axes(d) @ point)))
                if xy is not None
                else None,
            )
            results[key] = outcome
    return results


def evaluate(index, item, part, readers):
    point = marker(item.seed)
    inputs = cameras(item, part)
    observed, calls, receipt = freeze(inputs, readers, point)
    row = dict(
        index=index,
        scene=asdict(item),
        marker_mm=point.tolist(),
        observations=observed,
        receipt=receipt,
        results=execute(item, calls, point),
    )
    return row, (calls, inputs)


def selected(row, key, method):
    action = row["observations"][key]["commands"][method]
    if action is None or row["scene"]["label"] != "pick":
        return None
    return row["results"][digest(canonical(action))]


def events(row, key, method):
    out = dict.fromkeys(EVENTS, False)
    v = selected(row, key, method)
    if v is None:
        out["holds"] = row["observations"][key]["commands"][method] is None
        out["wrong_tool"] = not out["holds"]
    else:
        for k in ("mechanical", "verified", "unintended_contact", "lost"):
            out[k] = v[k]
        out["mechanical_refusal"] = not v["mechanical"]
        out["other_failure"] = v["mechanical"] and not any(
            v[k] for k in ("verified", "unintended_contact", "lost")
        )
        for mm in (5, 10):
            out[f"within_{mm}"] = v["verified"] and v["error_mm"] <= mm
    return out


def validate_plan(snapshot):
    plan = snapshot["plan"]
    options = plan["candidates"]
    commands = snapshot["commands"]
    old = commands["original"]
    base = plan["grip"]
    if (
        set(commands) != set(R.METHODS)
        or set(plan["choices"]) != set(R.METHODS)
        or (old is not None) != base["proposed"]
        or bool(plan["original"]) != base["proposed"]
        or (plan["withheld"] is not None) != (base["outcome"] in R.RECONSIDER)
        or plan["counts"].get("available", 0) != len(options)
        or options
        and not plan["withheld"]
    ):
        raise ValueError("changed baseline or candidate count")
    if not options:
        if any(i is not None for i in plan["choices"].values()) or any(
            v != old for v in commands.values()
        ):
            raise ValueError("overrode an admitted action or unchanged refusal")
        return
    prior = plan["withheld"]["pick"]["chosen"]
    taken = {(prior["index"], tuple(prior["pixel"]))}
    order = []
    ranks = []
    for candidate in options:
        grip = candidate["grip"]
        p = candidate["pick"]
        q = p["chosen"]
        pixel = (q["index"], tuple(q["pixel"]))
        passed = candidate["perturbations"]
        prediction = candidate["estimate"]
        if (
            pixel in taken
            or np.linalg.norm(np.subtract(q["point"][:2], prior["point"][:2]))
            < R.MIN_SEPARATION
            or not grip["proposed"]
            or grip["frames"] != base["frames"]
            or set(passed) != set(R.TESTS)
            or any(type(x) is not bool for x in passed.values())
            or candidate["accuracy_mm"]
            != prediction["error_mm"] + prediction["radius_mm"]
            or candidate["lower_m"] < R.P.MIN_LEVER
            or candidate["paired"] < 0
            or not np.allclose(
                np.array(candidate["axes"]) @ candidate["landing"] * 1000,
                prediction["chosen_mm"],
                rtol=0,
                atol=1e-8,
            )
        ):
            raise ValueError("invalid alternate contact")
        taken.add(pixel)
        tie = (abs(candidate["shift_m"] - 0.024), -p["score"], *pixel)
        order.append(tie)
        ranks.append((-sum(passed.values()), candidate["accuracy_mm"], *tie))
    best = min(range(len(options)), key=ranks.__getitem__)
    robust = best if ranks[best][0] == -len(R.TESTS) else None
    expected = dict(
        original=None,
        first=min(range(len(options)), key=order.__getitem__),
        ranked=best,
        robust=robust,
        strict=robust if ranks[best][1] <= release.TOLERANCE_MM else None,
    )
    if expected != plan["choices"]:
        raise ValueError("different robust or ranked contact")
    for k, i in expected.items():
        target = (
            {f: options[i][f] for f in ("pick", "landing", "turn", "axes")}
            if i is not None
            else None
        )
        if commands[k] != target:
            raise ValueError("different physical command")


def validate_result(command, trial, marker_mm):
    axes = np.asarray(command["axes"])
    if (
        axes.shape != (2, 2)
        or not np.allclose(axes @ axes.T, np.eye(2), atol=1e-8, rtol=0)
        or np.linalg.norm(command["landing"]) > 0.020001
        or command["landing"] != trial["landing"]
        or command["turn"] != trial["turn"]
        or trial["mechanical"] != (trial["witness"] is not None)
        or trial["verified"]
        != (
            trial["visible"]
            and trial["phase"] == "verified"
            and trial["physical"] == "verified"
            and trial["mechanical"]
            and not trial["unintended_contact"]
        )
        or trial["unintended_contact"]
        != (
            trial["obstacle_hit"] is not None
            or trial["reason"] in ("pad_hit_table", "pad_hit_other_part")
        )
        or trial["lost"] != (trial["reason"] == "lost_grip")
        or any(
            (trial[k] is not None) != trial["verified"]
            for k in ("error_mm", "xy_mm", "trajectory")
        )
        or trial["verified"]
        and (
            trial["lost"]
            or abs(
                np.linalg.norm(np.subtract(trial["xy_mm"], axes @ marker_mm))
                - trial["error_mm"]
            )
            > 1e-8
        )
    ):
        raise ValueError("invalid measured transfer")


def vector(row, part):
    observations = row["observations"]
    if (
        set(observations) != set(conditions(part))
        or row["receipt"] != digest(canonical(observations))
        or marker(row["scene"]["seed"]).tolist() != row["marker_mm"]
    ):
        raise ValueError("different pre-pick evidence")
    keys = set()
    data = []
    for cond in conditions(part):
        snapshot = observations[cond]
        validate_plan(snapshot)
        for k in R.METHODS:
            trial = selected(row, cond, k)
            if trial is not None:
                action = snapshot["commands"][k]
                validate_result(action, trial, row["marker_mm"])
                keys.add(digest(canonical(action)))
            values = events(row, cond, k)
            data.append([values[f] for f in EVENTS])
    if set(row["results"]) != keys:
        raise ValueError("unrequested or missing transfer")
    return np.array(data, np.uint8)


def generate(part, i, readers, pilot):
    row, _ = evaluate(i, fixture(part, i, pilot), part, readers)
    return row, dict(events=vector(row, part))


def repository(folder, part, b, pilot):
    def check(arrays, n):
        y = arrays["events"]
        if (
            set(arrays) != {"events"}
            or y.dtype != np.uint8
            or y.max() > 1
            or y.shape != (n, len(conditions(part)) * len(R.METHODS), len(EVENTS))
        ):
            raise ValueError("bad incident array")

    recipe = dict(
        format="alternative-contact-study-v1",
        scope="synthetic",
        approval=False,
        part=part,
        pilot=pilot,
        groups=12 if pilot else SIZES[part],
        chunk=3 if pilot else 6,
        methods=list(R.METHODS),
        conditions=list(conditions(part)),
        events=list(EVENTS),
        prior=A.code(),
        profile=estimate.PROFILE,
        calibration=b.key,
        witness=A.previous.PROFILE.sha256,
        trial=digest(Path(__file__).read_bytes()),
        sources={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (
                R,
                release,
                projection,
                estimate,
                R.C,
                R.P,
                R.policy,
                R.contrast,
                R.landing,
                R.previous,
                T,
                T.trajectory,
                texture,
            )
        },
        numpy=np.__version__,
        opencv=cv.__version__,
        mujoco=mujoco.mj_versionString(),
    )
    return Archive(folder / part, recipe, check)


def load(folder, part, b, pilot):
    src = repository(folder, part, b, pilot)
    rows = []
    for i, (row, data) in enumerate(src.read()):
        if (
            row["index"] != i
            or row["scene"] != asdict(fixture(part, i, pilot))
            or not np.array_equal(vector(row, part), data["events"])
        ):
            raise ValueError("changed physical or sensor measurements")
        rows.append(row)
    return rows, src.inventory()[1]


def arguments(p):
    p.add_argument("root", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("parts", nargs="+", choices=tuple(SIZES))
    a = p.parse_args()
    cv.setNumThreads(1)
    b = estimate.Readers.load()
    for part in a.parts:
        src = repository(a.root, part, b, a.pilot)
        key = src.publish(
            lambda i: generate(part, i, b, a.pilot),
            verify=a.verify,
            progress=lambda n, t: print(
                part, n, src.recipe["groups"], round(t, 1), flush=True
            ),
        )
        rows, verified = load(a.root, part, b, a.pilot)
        if key != verified:
            raise ValueError("changed contact archive")
        print(part, key, len(rows), flush=True)


if __name__ == "__main__":
    main()
