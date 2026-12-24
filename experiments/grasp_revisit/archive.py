"""Disjoint synthetic scenes for a paired inspection and transfer comparison."""

from __future__ import annotations
import argparse
from pathlib import Path
from dataclasses import asdict
import cv2
import numpy as np
import mujoco
from study_io import blocks
from rover_replay import records, manip_exchange
from rover_replay.manip import arm
from grip_depth import scene
from . import recording, trial, policy

SOLID = ("solid0", "solid1", "solid2")
STRESS = "stress"
WRONG = ("wrong0", "wrong1")
PARTS = (*SOLID, STRESS, *WRONG)
FLAGS = (
    "proposed",
    "verified",
    "selected",
    "wrong_tool",
    "unintended_contact",
    "mechanical",
)
PROFILE = records.Profile.read()


def jobs(name, pilot):
    if name not in PARTS:
        raise ValueError("unknown grasp split")
    start = (49260000 if pilot else 45210000) + PARTS.index(name) * 100000
    levels = scene.DISTORTIONS
    if name in WRONG:
        pairs = [(s, t) for s in levels for t in trial.WRONG]
        for i in range(12 if pilot else 16 * len(pairs)):
            style, t = pairs[(i * 13 if pilot else i) % len(pairs)]
            case = trial.barriers.CASES[(i // len(pairs) + i % len(pairs)) % 6]
            yield trial.Scene(start + i, case, style, t)
    else:
        cases = trial.SHIFTS if name == STRESS else trial.barriers.CASES
        pairs = [(k, s) for k in cases for s in levels]
        n = 48 if name == STRESS else 20
        for i in range(12 if pilot else n * len(pairs)):
            k, s = pairs[(i * 7 if pilot else i) % len(pairs)]
            yield trial.Scene(start + i, k, s)


def code():
    sources = {
        "archive": Path(__file__),
        "blocks": Path(blocks.__file__),
        "policy": Path(policy.__file__),
        "trial": Path(trial.__file__),
        "recording": Path(recording.__file__),
    }
    for p in Path(arm.__file__).parent.glob("*.py"):
        if p.stem in (
            "arm",
            "calibration",
            "custody",
            "gripper",
            "jaw",
            "physics",
            "pick_trial",
            "seat",
        ):
            sources["manip." + p.stem] = p
    for k in (
        "active",
        "balance",
        "barriers",
        "burst",
        "center",
        "clearance",
        "contact",
        "guard_trial",
        "head_data",
        "head_observer",
        "multiview",
        "pair_review",
        "placement",
        "proposal",
        "register",
        "scene",
        "surface",
    ):
        sources["grip_depth." + k] = Path(scene.__file__).with_name(k + ".py")
    for k in ("records", "clock", "executive", "delivery_trial", "manip_exchange"):
        sources["rover_replay." + k] = Path(manip_exchange.__file__).with_name(
            k + ".py"
        )
    return {k: records.digest(v.read_bytes()) for k, v in sources.items()}


def vector(row):
    out = []
    if set(row["outcomes"]) != set(policy.POLICIES):
        raise ValueError("missing policy")
    for k in policy.POLICIES:
        v = row["outcomes"][k]
        if any(type(v[x]) is not bool for x in FLAGS) or v["frames"] not in (5, 9):
            raise ValueError("invalid observation result")
        if v["verified"] and not (
            v["proposed"]
            and v["mechanical"]
            and v["visible"] is True
            and v["witness"] == "verified"
            and v["physical"] == "verified"
            and not v["unintended_contact"]
        ):
            raise ValueError("unsupported completion")
        if v["wrong_tool"] != (v["selected"] and row["scene"]["label"] != "pick"):
            raise ValueError("inconsistent target")
        if v["frames"] == 9 and (
            v["initial"] != "clearance"
            or row["missing"] < 0.16
            or k in ("current", "fine")
        ):
            raise ValueError("unexpected second observation")
        out.append([*(int(v[x]) for x in FLAGS), int(v["frames"] == 9)])
    return np.asarray(out, dtype=np.uint8)


def validate(x, n):
    if (
        set(x) != {"status"}
        or x["status"].shape != (n, len(policy.POLICIES), len(FLAGS) + 1)
        or x["status"].dtype != np.uint8
        or x["status"].max() > 1
    ):
        raise ValueError("invalid grasp outcome block")


def archive(out, name, models, pilot):
    items = tuple(jobs(name, pilot))
    recipe = dict(
        format="grasp-revisit-trials-1",
        scope="synthetic",
        pilot=pilot,
        part=name,
        groups=len(items),
        chunk=3 if pilot else 12,
        code=code(),
        profile=PROFILE.sha256,
        models=models.profiles,
        versions=dict(
            numpy=np.__version__,
            opencv=cv2.__version__,
            physics=mujoco.mj_versionString(),
        ),
        policies=list(policy.POLICIES),
        fields=[*FLAGS, "revisit"],
    )
    return blocks.Archive(out / name, recipe, validate), items


def load(out, name, models, *, pilot=False):
    store, items = archive(out, name, models, pilot)
    key = store.inventory()[1]
    rows = []
    for item, (row, x) in zip(items, store.read(), strict=True):
        if row["scene"] != asdict(item) or not np.array_equal(x["status"], vector(row)):
            raise ValueError("scene order or score mismatch")
        rows.append(row)
    return rows, key


def build(out, name, models, *, pilot=False, verify=False):
    store, items = archive(out, name, models, pilot)

    def collect(i):
        row = dict(index=i, **trial.run(items[i], models, PROFILE))
        return row, dict(status=vector(row))

    key = store.publish(
        collect,
        verify=verify,
        progress=lambda j, t: print(name, j, len(items), round(t, 2), flush=True),
    )
    if load(out, name, models, pilot=pilot)[1] != key:
        raise ValueError("archive changed")
    return key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("head", "surface", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("parts", choices=PARTS, nargs="+")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    models = recording.Models.load(args.head, args.surface)
    for part in args.parts:
        print(
            part,
            build(args.out, part, models, pilot=args.pilot, verify=args.verify),
            flush=True,
        )


if __name__ == "__main__":
    main()
