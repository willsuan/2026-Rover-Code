"""Measure alternate releases from a common, byte-checked lift prefix."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import mujoco
import numpy as np
from active_grasp import archive as A, calibrate, precision_trial
from grasp_revisit import recording as R, trial as T
from grip_depth.contact import DESTINATION
from grip_search.archive import Small
from rover_replay.records import canonical, digest, natural
from study_io.blocks import Archive
from . import candidates as C, trajectory


SIZES = dict(fit=384, dev=96, matched=240, appearance=192, negative=144)
PARTS = tuple(SIZES)
FIELDS = (
    "x_mm",
    "y_mm",
    "verified",
    "unintended_contact",
    "lost",
    "drift_mm",
    "travelled",
)
FEATURES = ("state", "images", "history", "actions", "mask")


def fixture(part, i, pilot=False):
    natural(i, 0, (12 if pilot else SIZES[part]) - 1)
    seed = (1283120000 if pilot else 1283100000) + PARTS.index(part) * 1000 + i
    if part == "negative":
        label = T.WRONG[(i if pilot else i // 6) % len(T.WRONG)]
        return T.Scene(
            seed, T.barriers.CASES[(i + i // 72) % 6], T.scene.DISTORTIONS[i % 6], label
        )
    styles = (
        ("gravel", "dim", "glare", "steep")
        if part == "appearance"
        else ("clear", "holes")
    )
    look = styles[i % len(styles)]
    j = i // len(styles)
    case = ("small", "empty", "thin", "near", "small", "low", "distant", "tall")[j % 8]
    return Small(seed, "low", look) if case == "small" else T.Scene(seed, case, look)


def prefix(result):
    """Match jaw telemetry to measurements before the divergent commands."""
    if not result.get("departed"):
        return []
    trace = result["trace"]
    depart = next(i for i, x in enumerate(trace) if x[1] == "depart")
    controls = [v for v in result["jaw_feedback"] if v["ms"] <= trace[depart][0]]
    close = next(i for i, x in enumerate(trace) if x[1] == "close")
    shared = trace[:close]
    for sample, servo in zip(trace[close : depart + 1], controls, strict=True):
        if servo["ms"] != sample[0] or servo["trim_m"] is None:
            raise ValueError("mismatched lift feedback")
        shared.append([*sample, servo["left_n"], servo["right_n"], servo["trim_m"]])
    return shared


def launch(item, d):
    trial = T.simulate(item, d.choice.pick, d.landing)
    witness = T.inspect(trial, A.previous.PROFILE) if trial.get("inputs") else None
    return trial, witness


def outcome(d, result, witness, visible):
    hit = bool(result.get("unintended_contact"))
    verified = bool(
        visible
        and witness is not None
        and witness["phase"] == "verified"
        and result["outcome"] == "verified"
        and not hit
    )
    xy = None
    if verified:
        location = np.asarray(result["trace"][-1][5:7])
        xy = C.axes(d) @ (location - DESTINATION[:2])
        if not np.isclose(
            np.linalg.norm(xy), result["final_error_m"], atol=1.0e-9, rtol=0
        ):
            raise ValueError("terminal load and independent error differ")
        xy = (xy * 1000).tolist()
    return dict(
        landing=list(d.landing.offset_m),
        turn=d.landing.turn_rad,
        transfer=digest(canonical(result)),
        witness=digest(canonical(witness)) if witness else None,
        visible=visible,
        mechanical=witness is not None,
        verified=verified,
        unintended_contact=hit,
        obstacle_hit=result.get("obstacle_hit"),
        lost=result.get("reason") == "lost_grip",
        reason=result.get("reason")
        or (witness or {}).get("reason")
        or result["outcome"],
        departed=bool(result.get("departed")),
        xy_mm=xy,
        trajectory=trajectory.measurement(result["trace"]) if verified else None,
        drift_mm=1000 * result.get("carry_drift_m", 0.0),
        travelled=result.get("carry_clearance_m") is not None,
        elapsed_ms=result.get("elapsed_ms"),
    )


def execute(item, proposal):
    """Freeze choices before using the simulated tool or obstacle labels."""
    if item.label != "pick" or not proposal.bank:
        return [], []
    grip = proposal.source.choice.pick.chosen
    _, mask = T.scene.sequence(
        item.seed,
        item.label,
        item.style,
        look=T.head_data.LOOKS[grip.index],
        sample=1 + grip.index * 8,
        count=1,
        barriers=item.obstacles(),
    )
    visible = bool(mask.hit(grip.pixel))
    shared = []
    rows = []
    for index, d in enumerate(proposal.bank):
        result, witness = launch(item, d)
        start = prefix(result)
        if index == 0:
            shared = start
        elif result.get("inputs") and canonical(start) != canonical(shared):
            raise ValueError("different lift prefix")
        rows.append(outcome(d, result, witness, visible))
        if not shared:
            # An earlier failure belongs to every policy. Never start a
            # second simulation in the hope of obtaining a different lift.
            break
    return shared, rows


def targets(row):
    labels = np.zeros((C.K, len(FIELDS)), np.float32)
    mask = np.zeros(C.K, bool)
    results = row["rollouts"]
    active = row["prefix"] is not None
    n = row["candidates"]
    if (
        not 0 <= n <= C.K
        or row["proposal"]["proposed"] != (n > 0)
        or row["wrong_tool"] != (row["scene"]["label"] != "pick" and n > 0)
        or len(results) != (0 if row["wrong_tool"] or n == 0 else n if active else 1)
        or active
        and (not results or not results[0]["departed"] or len(row["prefix"]) != 64)
    ):
        raise ValueError("incomplete action set")
    for i, v in enumerate(results):
        if (
            v["mechanical"] != (v["witness"] is not None)
            or v["unintended_contact"]
            != (
                v["obstacle_hit"] is not None
                or v.get("reason") in ("pad_hit_table", "pad_hit_other_part")
            )
            or v["verified"] != (v["xy_mm"] is not None)
            or v["verified"] != (v.get("trajectory") is not None)
            or v["verified"]
            and (
                not v["visible"]
                or not v["mechanical"]
                or v["unintended_contact"]
                or v["lost"]
            )
            or v["mechanical"]
            and active != v["departed"]
            or np.linalg.norm(v["landing"]) > 0.020001
            or v["turn"] != results[0]["turn"]
        ):
            raise ValueError("inconsistent transfer")
        if active:
            mask[i] = True
            labels[i] = [*(v["xy_mm"] or [0.0, 0.0]), *(v[k] for k in FIELDS[2:])]
    return mask, labels


def generate(part, i, readers, pilot=False):
    scene = fixture(part, i, pilot)
    spec, rgb, z = calibrate.unpack(scene)
    proposal = C.propose(spec, rgb, z, readers)
    start, rows = execute(scene, proposal)
    row = dict(
        index=i,
        scene=asdict(scene),
        capture=digest(canonical(spec)),
        proposal=R.describe(proposal.source),
        candidates=len(proposal.bank),
        wrong_tool=bool(scene.label != "pick" and proposal.bank),
        prefix=digest(canonical(start)) if start else None,
        rollouts=rows,
    )
    mask, labels = targets(row)
    history = C.telemetry(start) if start else np.zeros(C.HISTORY, np.float32)
    return row, dict(
        images=proposal.images,
        state=proposal.state,
        actions=proposal.actions,
        history=history,
        mask=mask,
        labels=labels,
    )


def validate(arrays, n):
    dimensions = dict(
        state=(C.STATE,),
        images=C.IMAGE,
        actions=(C.K, 4),
        history=C.HISTORY,
        mask=(C.K,),
        labels=(C.K, len(FIELDS)),
    )
    if set(arrays) != set(dimensions):
        raise ValueError("missing decision arrays")
    for key, shape in dimensions.items():
        v = arrays[key]
        dtype = {"images": np.float16, "mask": np.bool_}.get(key, np.float32)
        if v.shape != (n, *shape) or v.dtype != dtype or not np.isfinite(v).all():
            raise ValueError("malformed " + key)
    if arrays["labels"][~arrays["mask"]].any():
        raise ValueError("unobserved target")


def repository(root, part, readers, pilot):
    recipe = dict(
        format="paired-release-futures-v1",
        scope="synthetic",
        part=part,
        pilot=pilot,
        groups=12 if pilot else SIZES[part],
        chunk=3 if pilot else 8,
        features=list(FEATURES),
        targets=list(FIELDS),
        prior=A.code(),
        calibration=readers.key,
        observer=digest(Path(C.__file__).read_bytes()),
        trajectory=digest(Path(trajectory.__file__).read_bytes()),
        trial=digest(Path(__file__).read_bytes()),
        profile=A.previous.PROFILE.sha256,
        numpy=np.__version__,
        opencv=cv.__version__,
        mujoco=mujoco.mj_versionString(),
    )
    return Archive(root / part, recipe, validate)


def load(root, part, readers, pilot=False):
    src = repository(root, part, readers, pilot)
    records = []
    for i, (row, data) in enumerate(src.read()):
        mask, labels = targets(row)
        if (
            row["scene"] != asdict(fixture(part, i, pilot))
            or not np.array_equal(mask, data["mask"])
            or not np.array_equal(labels, data["labels"])
        ):
            raise ValueError("mismatched scene and commands")
        records.append((row, data))
    rows = [r for r, _ in records]
    if len({r["capture"] for r in rows}) != len(rows):
        raise ValueError("repeated observations")
    arrays = {k: np.stack([d[k] for _, d in records]) for k in records[0][1]}
    return rows, arrays, src.inventory()[1]


def arguments(p):
    p.add_argument("thresholds", type=Path)
    p.add_argument("offsets", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")


def readers(a):
    # Pilots always use the exact same prior readers as full runs.
    return precision_trial.Readers.load(a.thresholds, a.offsets)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("parts", nargs="+", choices=PARTS)
    a = p.parse_args()
    r = readers(a)
    cv.setNumThreads(0)
    for part in a.parts:
        src = repository(a.root, part, r, a.pilot)
        key = src.publish(
            lambda i: generate(part, i, r, a.pilot),
            verify=a.verify,
            progress=lambda n, t: print(
                part, n, src.recipe["groups"], round(t, 1), flush=True
            ),
        )
        rows, arrays, receipt = load(a.root, part, r, a.pilot)
        if key != receipt:
            raise ValueError("changed inventory")
        n = arrays["mask"].sum(1)
        print(
            part,
            key,
            dict(starts=len(rows), multiple=int((n > 1).sum()), commands=int(n.sum())),
            flush=True,
        )


if __name__ == "__main__":
    main()
