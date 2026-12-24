"""Compare eligible alternative grips in fresh free-load simulations."""

from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import argparse
import io
import cv2
import numpy as np
import mujoco
from rover_replay.records import canonical, digest, natural
from study_io import blocks
from grasp_revisit import archive as A, trial as T, recording as R
from . import choose as B

STRESS = ("stress0", "stress1")
PARTS = (*STRESS, "solid", "small", "negative")
COUNTS = (384, 384, 432, 288, 432)
FIELDS = (
    "proposed",
    "selected",
    "mechanical",
    "verified",
    "wrong_tool",
    "unintended_contact",
)


class Small(T.Scene):
    def obstacles(self):
        rng = np.random.default_rng([self.seed, 91872])
        along = rng.uniform(-0.034, 0.036)
        side = rng.choice([-1.0, 1.0])
        length, width = rng.uniform(0.005, 0.014, 2)
        center = side * (rng.uniform(0.022, 0.034) + width / 2)
        return (
            tuple(
                map(float, (along, center, length, width, rng.uniform(0.005, 0.0085)))
            ),
        )


def fixture(part, i, pilot):
    if part not in PARTS:
        raise ValueError("unknown grip study")
    j = PARTS.index(part)
    n = 12 if pilot else COUNTS[j]
    natural(i, 0, n - 1)
    seed = (75039000 if pilot else 75081000) + 2000 * j + i
    style = T.scene.DISTORTIONS[i % 6]
    if part == "small":
        return Small(seed, "low", style)
    if part == "negative":
        label = T.WRONG[(i if pilot else i // 6) % len(T.WRONG)]
        case = T.barriers.CASES[(i // 72 + i // 6 + i % 6) % 6]
        return T.Scene(seed, case, style, label)
    cases = T.SHIFTS if part in STRESS else T.barriers.CASES
    case = cases[((i * 5 + i // 6) if pilot else i // 6) % len(cases)]
    return T.Scene(seed, case, style)


def read(spec, payload, models, rule):
    if digest(payload) != spec["sha256"]:
        raise ValueError("changed exposure")
    with np.load(io.BytesIO(payload), allow_pickle=False) as f:
        observation = R.prepare(spec, f["rgb"], f["depth"])
    return B.inspect(observation, models, rule)


def run(part, i, models, rule, pilot):
    item = fixture(part, i, pilot)
    spec, payload = item.images()
    result = read(spec, payload, models, rule)
    # This is the first access to observed ground truth after planning.
    outcomes = T.score(item, result.decisions, profile=A.PROFILE)
    row = dict(
        index=i,
        scene=asdict(item),
        capture=digest(canonical(spec)),
        status=result.status,
        counts=result.counts,
        outcomes=outcomes,
    )
    return row, dict(events=vector(row))


def vector(row):
    outcomes = row["outcomes"]
    if set(outcomes) != set(B.METHODS):
        raise ValueError("wrong search methods")
    parent = outcomes["adaptive"]
    checked = outcomes["height"]
    alternate = outcomes["alternate"]
    first = outcomes["first"]
    ranked = outcomes["balance"]
    status = row["status"]
    if status not in (
        "parent_declined",
        "unsupported",
        "retained",
        "veto",
        "uncalibrated",
    ):
        raise ValueError("unknown height result")
    if (
        (status == "parent_declined") == parent["proposed"]
        or (status == "retained") != checked["proposed"]
        or (alternate["proposed"] and alternate != first)
        or first["proposed"] != ranked["proposed"]
        or (status == "veto" and sum(row["counts"].values()) != 2 * len(B.OFFSETS))
        or (status != "veto" and row["counts"])
    ):
        raise ValueError("inconsistent alternative")
    result = []
    for method in B.METHODS:
        data = outcomes[method]
        if (
            any(type(data[k]) is not bool for k in FIELDS)
            or data["frames"] != parent["frames"]
            or (data["proposed"] and (not data["selected"] or not parent["proposed"]))
            or (
                method != "adaptive"
                and status != "veto"
                and data["proposed"]
                and data != parent
            )
            or data["wrong_tool"]
            != (data["selected"] and row["scene"]["label"] != "pick")
            or (
                data["verified"]
                and not (
                    data["mechanical"]
                    and data["proposed"]
                    and data["visible"] is True
                    and data["physical"] == "verified"
                    and data["witness"] == "verified"
                    and not data["unintended_contact"]
                    and not data["wrong_tool"]
                )
            )
        ):
            raise ValueError("inconsistent grasp result")
        result.append([int(data[k]) for k in FIELDS])
    return np.asarray(result, dtype="u1")


def validate(fields, n):
    if set(fields) != {"events"}:
        raise ValueError("missing outcome")
    y = fields["events"]
    if (
        y.shape != (n, len(B.METHODS), len(FIELDS))
        or y.dtype != np.uint8
        or y.max() > 1
    ):
        raise ValueError("invalid outcome")


def repository(root, part, models, rule, pilot):
    config = dict(
        format="grip-search-1",
        scope="synthetic",
        pilot=pilot,
        part=part,
        groups=12 if pilot else COUNTS[PARTS.index(part)],
        chunk=3 if pilot else 12,
        methods=list(B.METHODS),
        values=list(FIELDS),
        models=models.profiles,
        threshold=rule.key,
        profile=A.PROFILE.sha256,
        code={
            **A.code(),
            **B.S.parameters(),
            "search": digest(Path(B.__file__).read_bytes()),
            "experiment": digest(Path(__file__).read_bytes()),
        },
        numpy=np.__version__,
        opencv=cv2.__version__,
        mujoco=mujoco.mj_versionString(),
    )
    return blocks.Archive(root / part, config, validate)


def load(root, part, models, rule, pilot):
    src = repository(root, part, models, rule, pilot)
    result = []
    for i, (row, x) in enumerate(src.read()):
        if row["scene"] != asdict(fixture(part, i, pilot)) or not np.array_equal(
            vector(row), x["events"]
        ):
            raise ValueError("different grip inspection")
        result.append(row)
    return result, src.inventory()[1]


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("head", "surface", "weights", "threshold", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    return p


def inputs(a):
    cv2.setNumThreads(1)
    # Both the pilot and full comparison exercise the same fixed, calibrated
    # threshold. A calibration pilot with insufficient samples is ineligible.
    return R.Models.load(a.head, a.surface), B.S.Rule.load(a.weights, a.threshold)


def main():
    p = arguments()
    p.add_argument("parts", choices=PARTS, nargs="+")
    a = p.parse_args()
    models, rule = inputs(a)
    for name in a.parts:
        store = repository(a.root, name, models, rule, a.pilot)
        key = store.publish(
            lambda i: run(name, i, models, rule, a.pilot),
            verify=a.verify,
            progress=lambda j, t: print(
                name, j, store.recipe["groups"], round(t, 2), flush=True
            ),
        )
        if load(a.root, name, models, rule, a.pilot)[1] != key:
            raise ValueError("different archive")
        print(name, key, flush=True)


if __name__ == "__main__":
    main()
