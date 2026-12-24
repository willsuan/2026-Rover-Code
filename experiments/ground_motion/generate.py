"""Render the two observers' measurements once from each fresh drive."""

from __future__ import annotations
import argparse
from dataclasses import replace
from pathlib import Path
from collections import Counter

import cv2
import numpy as np

from rover_dynamics.observations import relative
from rover_replay.records import digest, natural
from study_io import blocks
from visual_motion import archive as A, scene as S, imu
from . import plane, observer as O

SEED = 734019
PILOT = 734020
TRAIN = S.TRAIN
OTHER = (
    "bands",
    "dust",
    "soft",
    "gap",
    "blind",
    "raised",
    "pitch",
    "bands_raised",
    "bands_pitch",
)
EVAL = ("test", "compound", *OTHER)
SIZES = {
    **dict.fromkeys(TRAIN, 512),
    "dev": 384,
    "calibration": 256,
    **dict.fromkeys(EVAL, 256),
    "test": 384,
}


def draw(seed, name, index):
    if name not in SIZES:
        raise ValueError("evidence group")
    natural(index, 0, SIZES[name] - 1)
    if name in (*TRAIN, "dev", "calibration"):
        case = S.draw(seed, name, index)
        # Increase ambiguous textures independently of mechanical configuration.
        code = (*TRAIN, "dev", "calibration").index(name)
        rng = np.random.default_rng([seed, code, index, 8701])
        if case.condition == "normal" and rng.random() < 0.42:
            case = replace(
                case, condition="bands", optical=replace(case.optical, material="bands")
            )
        return case
    style = (
        "bands" if name.startswith("bands") else name if name in S.SIZES else "compound"
    )
    case = S.draw(seed, style, index)
    mount = case.optical.mount
    if name.endswith("raised"):
        mount = replace(mount, vertical_m=mount.vertical_m + 0.050)
    if name.endswith("pitch"):
        mount = replace(mount, pitch=mount.pitch + 0.045)
    return replace(case, optical=replace(case.optical, mount=mount))


def collect(case):
    a, trace = S.acquire(case)
    data, reasons = S.reduce(a)
    view = O.Observer(S.MOUNT, None if a.frames[0] is None else a.frames[0].left)
    orient = imu.Attitude(a.start_up)
    sequence = []
    counts = Counter()
    for j, image in enumerate(a.frames[1:]):
        delta = orient.advance(a.gyro[j * 5 : j * 5 + 6])
        if np.float32(delta.angle / 0.1) != data["raw"][j, -1]:
            raise ValueError("rotation disagreement")
        x, reason = view.update(j + 1, None if image is None else image.left, delta)
        sequence.append(x)
        if reason:
            counts[reason] += 1
    data["ground"] = np.stack(sequence)
    data["truth"] = relative(trace.pose[None, 5::5], trace.pose[None, 0])[0].astype(
        "f4"
    )
    physics = S.identify(
        [a.wheel, a.gyro, a.start_up, a.command, *vars(trace).values()]
    )
    photos = S.identify(
        [v for im in a.frames if im is not None for v in (im.left, im.right)]
    )
    return dict(
        index=case.index,
        kind=case.kind,
        appearance=case.condition,
        gaps=list(case.dropped),
        physics=physics,
        views=photos,
        stereo=reasons,
        ground=dict(counts),
    ), data


def validate(x, n):
    if x["ground"].shape != (n, S.COUNT, O.WIDTH):
        raise ValueError("wrong ground shape")
    O.validate(x["ground"])
    A.validate({k: v for k, v in x.items() if k != "ground"}, n)


def repository(root, name, *, pilot=False):
    if name not in SIZES:
        raise ValueError("experiment part")
    spec = A.spec("test", 1, 1, SEED)
    code = {
        **spec["code"],
        "collector": digest(Path(__file__).read_bytes()),
        **{m.__name__: digest(Path(m.__file__).read_bytes()) for m in (plane, O)},
    }
    cfg = dict(
        format="ground-motion-1",
        scope="synthetic",
        pilot=pilot,
        part=name,
        code=code,
        seed=PILOT if pilot else SEED,
        groups=3 if pilot else SIZES[name],
        chunk=2 if pilot else 8,
        versions=spec["versions"],
    )
    return blocks.Archive(root / name, cfg, validate)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parts", choices=SIZES, nargs="+")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    for part in a.parts:
        repo = repository(a.root, part, pilot=a.pilot)
        n = repo.recipe["groups"]
        key = repo.publish(
            lambda i: collect(draw(repo.recipe["seed"], part, i)),
            verify=a.verify,
            progress=lambda k, t: print(part, k, n, round(t, 2), flush=True),
        )
        print(part, key, flush=True)


if __name__ == "__main__":
    main()
