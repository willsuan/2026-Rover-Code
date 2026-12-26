"""Pair alternative wrist turns from one camera record and identical pre-lift state."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import mujoco
import numpy as np
from active_grasp import archive as A, calibrate
from arm_futures import trial as T
from grip_recourse import trial as G
from rover_replay.records import canonical, digest, natural
from study_io.blocks import Archive

from . import reader as R

SIZES = dict(matched=192, appearance=192, negative=72)
START = 1291100000
PILOT = 1291120000
EVENTS = (*G.EVENTS, "within_1", "triggered", "changed", "veto")


def fixture(part, i, pilot=False):
    natural(i, 0, (12 if pilot else SIZES[part]) - 1)
    seed = (PILOT if pilot else START) + 1000 * list(SIZES).index(part) + i
    return replace(T.fixture(part, i, pilot), seed=seed)


def marker(seed):
    rng = np.random.default_rng([seed, 712910])
    theta = rng.uniform(-np.pi, np.pi)
    return 12 * np.sqrt(rng.random()) * np.array([np.cos(theta), np.sin(theta)])


def visible(item, grip):
    _, mask = T.T.scene.sequence(
        item.seed,
        item.label,
        item.style,
        look=T.T.head_data.LOOKS[grip.index],
        sample=1 + grip.index * 8,
        count=1,
        barriers=item.obstacles(),
    )
    return bool(mask.hit(grip.pixel))


def freeze(views, q, b):
    scene = R.E.observe(*views, b)
    families, plans = R.review(scene, q, b.model)
    calls = {k: v.release if v else None for k, v in plans.items()}
    evidence = dict(
        marker_mm=q.tolist(),
        capture=digest(canonical(views[0])),
        grip=R.recording.describe(scene.source),
        pick=asdict(scene.source.choice.pick) if scene.bank else None,
        families=families,
    )
    return evidence, digest(canonical(evidence)), scene, calls


def key(turn, landing):
    return digest(canonical([turn, list(landing)]))


def execute(item, calls, q):
    records = {}
    common = None
    contact = None
    if item.label != "pick":
        return records
    for d in calls.values():
        if d is None:
            continue
        identity = key(d.landing.turn_rad, d.landing.offset_m)
        if identity in records:
            continue
        if contact is None:
            contact = visible(item, d.choice.pick.chosen)
        raw, witness = T.launch(item, d)
        result = T.outcome(d, raw, witness, contact)
        digest_lift = digest(canonical(T.prefix(raw))) if result["departed"] else None
        if digest_lift is not None:
            if common is not None and common != digest_lift:
                raise ValueError("changed departure trace")
            common = digest_lift
        xy = result["xy_mm"]
        result.update(
            phase=witness["phase"] if witness else None,
            physical=raw["outcome"],
            prefix=digest_lift,
            roll_nm=raw.get("peak_roll_nm"),
            heading_error_rad=raw.get("heading_error_rad") if xy is not None else None,
            error_mm=float(np.linalg.norm(np.subtract(xy, R.C.axes(d) @ q)))
            if xy is not None
            else None,
        )
        records[identity] = result
    return records


def family(row, method):
    return row["evidence"]["families"].get(
        "geometry" if method in R.GEOMETRY else "camera"
    )


def option(row, method):
    group = family(row, method)
    if not group:
        return None
    i = group["indices"][method]
    if i is None:
        return None
    return group["fixed"] if i == "fixed" else group["options"][i]


def selected(row, method):
    proposal = option(row, method)
    if proposal is None or row["scene"]["label"] != "pick":
        return None
    return row["results"][key(proposal["turn"], proposal["landing"])]


def events(row, method):
    group = family(row, method)
    proposal = option(row, method)
    result = selected(row, method)
    flags = dict.fromkeys(EVENTS, False)
    flags.update(
        holds=proposal is None,
        wrong_tool=proposal is not None and result is None,
        veto=group is not None and proposal is None,
        triggered=bool(group and group["trigger"]),
        changed=bool(
            group
            and proposal is not None
            and proposal["turn"] != group["fixed"]["turn"]
        ),
    )
    if result:
        for k in ("mechanical", "verified", "unintended_contact", "lost"):
            flags[k] = result[k]
        flags["mechanical_refusal"] = not result["mechanical"]
        flags["other_failure"] = result["mechanical"] and not any(
            result[k] for k in ("verified", "unintended_contact", "lost")
        )
        for mm in (1, 5, 10):
            flags[f"within_{mm}"] = result["verified"] and result["error_mm"] <= mm
    return flags


def evaluate(part, i, b, pilot):
    item = fixture(part, i, pilot)
    q = marker(item.seed)
    views = calibrate.unpack(item)
    record, receipt, scene, calls = freeze(views, q, b)
    row = dict(
        index=i,
        scene=asdict(item),
        evidence=record,
        receipt=receipt,
        results=execute(item, calls, q),
    )
    return row, (scene, calls, views)


def check_option(record, geometry):
    axes = np.asarray(record["axes"])
    if (
        axes.shape != (2, 2)
        or not np.allclose(axes @ axes.T, np.eye(2), atol=1e-8, rtol=0)
        or record["turn"] not in R.TURNS
        or (record["radius_mm"] is None) != geometry
        or record["inset_mm"] not in R.INSETS
        or np.linalg.norm(record["landing"]) > 0.020001
        or not np.allclose(
            axes @ record["landing"] * 1000, record["chosen_mm"], atol=1e-8, rtol=0
        )
        or abs(
            np.linalg.norm(np.subtract(record["request_mm"], record["chosen_mm"]))
            - record["error_mm"]
        )
        > 1e-7
        or record["checks"] is not None
        and not 0 <= record["checks"] <= R.TESTS
        or record["guarded"]
        != (
            record["checks"] == R.TESTS
            and not geometry
            and record["error_mm"] + record["radius_mm"] <= R.MM
        )
    ):
        raise ValueError("inconsistent wrist proposal")
    return SimpleNamespace(**record)


def check_family(group, geometry):
    methods = R.GEOMETRY if geometry else R.CAMERA
    fixed = check_option(group["fixed"], geometry)
    options = [check_option(v, geometry) for v in group["options"]]
    trigger = fixed.error_mm > R.MM
    seen = []
    for attempt in group["history"]:
        for trial in attempt["tested"]:
            i = trial["index"]
            if i is not None:
                seen.append(i)
                candidate = options[i]
                if (
                    candidate.turn != attempt["turn"]
                    or candidate.request_mm != attempt["request_mm"]
                    or candidate.radius_mm != attempt["radius_mm"]
                    or candidate.inset_mm != trial["inset_mm"]
                ):
                    raise ValueError("changed candidate origin")
    if (
        group["trigger"] != trigger
        or not trigger
        and group["history"]
        or seen != list(range(len(options)))
        or any(c.turn == fixed.turn or c.error_mm > R.MM for c in options)
    ):
        raise ValueError("inconsistent heading search")
    assignments = {}
    for method in methods:
        i = R.select(options, fixed, method)
        if i is None and not (method in ("fixed_veto", "guarded_veto") and trigger):
            i = "fixed"
        assignments[method] = i
    if assignments != group["indices"]:
        raise ValueError("changed turn assignment")


def vector(row):
    q = marker(row["scene"]["seed"])
    obs = row["evidence"]
    groups = obs["families"]
    if (
        digest(canonical(obs)) != row["receipt"]
        or q.tolist() != obs["marker_mm"]
        or bool(groups) != obs["grip"]["proposed"]
        or bool(groups) != (obs["pick"] is not None)
        or groups
        and set(groups) != {"geometry", "camera"}
    ):
        raise ValueError("different marker, grip or camera records")
    for k, group in groups.items():
        check_family(group, k == "geometry")
    expected = set()
    histories = set()
    rows = []
    for method in R.METHODS:
        proposal = option(row, method)
        trial = selected(row, method)
        if trial is not None:
            identity = key(proposal["turn"], proposal["landing"])
            expected.add(identity)
            G.validate_result(proposal, trial, q)
            if trial["departed"]:
                if not trial["prefix"]:
                    raise ValueError("missing matched departure")
                histories.add(trial["prefix"])
        y = events(row, method)
        rows.append([y[k] for k in EVENTS])
    if set(row["results"]) != expected or len(histories) > 1:
        raise ValueError("changed physical branch or departure")
    return np.array(rows, np.uint8)


def generate(part, i, b, pilot):
    row, _ = evaluate(part, i, b, pilot)
    return row, dict(events=vector(row))


def repository(folder, part, b, pilot):
    def check(arrays, n):
        y = arrays["events"]
        if (
            set(arrays) != {"events"}
            or y.dtype != np.uint8
            or y.max() > 1
            or y.shape != (n, len(R.METHODS), len(EVENTS))
        ):
            raise ValueError("invalid wrist outcome array")

    recipe = dict(
        format="free-heading-trial-v1",
        scope="synthetic",
        approval=False,
        orientation_free=True,
        part=part,
        pilot=pilot,
        groups=12 if pilot else SIZES[part],
        chunk=3 if pilot else 6,
        methods=list(R.METHODS),
        events=list(EVENTS),
        prior=A.code(),
        profile=R.E.PROFILE,
        calibration=b.key,
        witness=A.previous.PROFILE.sha256,
        trial=digest(Path(__file__).read_bytes()),
        sources={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (
                R,
                R.R,
                R.P,
                R.E,
                R.C,
                R.E.P,
                T,
                T.T,
                T.trajectory,
                G,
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
            or not np.array_equal(vector(row), data["events"])
        ):
            raise ValueError("different wrist measurements")
        rows.append(row)
    return rows, src.inventory()[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    G.arguments(p)
    p.add_argument("parts", nargs="+", choices=tuple(SIZES))
    a = p.parse_args()
    cv.setNumThreads(1)
    b = R.E.Readers.load()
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
            raise ValueError("changed wrist archive")
        print(part, key, len(rows), flush=True)


if __name__ == "__main__":
    main()
