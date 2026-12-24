"""Rolling contact simulations with camera evidence before the decision only."""

from __future__ import annotations

import argparse
from pathlib import Path
from dataclasses import dataclass, asdict

import cv2
import numpy as np
from response_study import drives
from rover_dynamics import observations as o
from rover_dynamics.run import Rig, Motor
from rover_replay.records import canonical, digest, natural
from study_io import blocks
from visual_motion import archive as A, scene as V, render, imu, optical, evidence
from wheel_localization import signals as S

SCALE = 1024
TRAIN = tuple(f"fit-{j:02d}" for j in range(24))
HELD = drives.PAIRED
PARTS = (*TRAIN, "dev", *HELD)
TEST_SEED = 583019
START = 12
END = 40
HISTORY = 20
STEPS = 70


@dataclass(frozen=True)
class Index:
    name: str
    seed: int
    count: int
    source: str
    start: int
    camera_seed: int

    @classmethod
    def make(cls, name, pilot):
        if name not in PARTS or type(pilot) is not bool:
            raise ValueError("response part")
        fit = name in TRAIN
        start = TRAIN.index(name) * SCALE if fit else 0
        seed = 4857 if pilot else TEST_SEED if name in HELD else drives.SEED
        count = 2 if pilot else (2048 if name == "dev" else SCALE)
        code = 387 if fit else 2814 if name == "dev" else 711
        camera_seed = int(np.random.SeedSequence([seed, code]).generate_state(1)[0])
        return cls(name, seed, count, "fit" if fit else name, start, camera_seed)


def layout():
    return dict(
        request=(STEPS, 2),
        gyro=(END,),
        images=(END - START, 4, 14),
        quality=(END - START, 8),
        past=(HISTORY, 3),
        privileged=(HISTORY, 7),
        path=(STEPS - END, 3),
    )


def check(data, n):
    expected = layout()
    if set(data) != set(expected):
        raise ValueError("unexpected sensor fields")
    for k, shape in expected.items():
        a = data[k]
        if a.shape != (n, *shape) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError("invalid response record " + k)
    if (
        data["request"][:, -10:].any()
        or np.max(abs(data["request"])) > 0.95001
        or np.max(abs(data["privileged"])) > 20
        or np.max(abs(data["path"])) > 12
        or np.max(abs(data["past"])) > 12
        or np.max(abs(data["gyro"])) > 10
    ):
        raise ValueError("unexpected drive")
    rates = S.Evidence(
        "none",
        data["request"][:, START:END],
        np.empty((n, END - START, 0)),
        data["gyro"][:, START:],
    )
    evidence.View(rates, data["images"], data["quality"])


def recipe(key, pilot):
    code = A.dependencies()
    for mod in (drives, evidence):
        code[mod.__name__] = digest(Path(mod.__file__).read_bytes())
    code["record"] = digest(Path(__file__).read_bytes())
    return dict(
        format="camera-response-1",
        scope="synthetic",
        pilot=pilot,
        spec=asdict(key),
        groups=key.count,
        chunk=2 if pilot else 16,
        code=code,
        versions=A.spec("dev", 1, 1, 1)["versions"],
    )


def repository(root, name, *, pilot=False):
    key = Index.make(name, pilot)
    return blocks.Archive(root / name, recipe(key, pilot), check)


def appearance(key, i):
    k = key.start + natural(i, 0, key.count - 1)
    case = V.draw(key.camera_seed, "dev", k)
    # Put all eight lost frames and both surviving boundaries in the measured window.
    if case.dropped:
        first = HISTORY + 1 + (case.dropped[0] - 6) % 12
        missing = tuple(range(first, first + 8))
    else:
        missing = ()
    return case, missing


def simulate(key, i):
    camera, missing = appearance(key, i)
    index = key.start + i
    floor, motor, requests = drives.specimen(key.seed, key.source, index)
    rig = Rig(floor, Motor(**motor))
    noise = V.noise(camera.errors)
    up = rig.data.body("base_link").xmat.reshape(3, 3)[2].copy() + noise.up
    attitude = imu.Attitude(up)
    operator = optical.Observer(V.MOUNT)
    factory = render.Renderer(camera.texture, camera.optical)
    photos = []

    def capture(k):
        if k in missing:
            return None
        image = factory.capture(rig, k)
        photos.extend((image.left, image.right))
        return image

    rates = [rig.data.qvel[3:6].copy()]
    turns = []
    reports = []
    poses = []
    measured = []
    for k, u in enumerate(requests, 1):
        for _ in range(S.BLOCK):
            state = rig.tick(*map(float, u))
            if state.belly:
                raise RuntimeError("unexpected contact on flat course")
            if k <= END:
                rates.append(rig.data.qvel[3:6].copy())
        poses.append(state.pose)
        if k <= END:
            end = k * S.BLOCK + 1
            samples = np.stack(rates[-6:]) + noise.gyro[end - 6 : end]
            delta = attitude.advance(samples)
            turns.append(delta.angle / S.DT)
            if k == START:
                operator.start(capture(k))
            elif k > START:
                reports.append(operator.observe(k - START, capture(k), delta))
            if k > HISTORY:
                measured.append(np.append(state.rates, state.twist[2]))

    path = np.stack(poses)

    def relative(first, last):
        # For byte agreement, unwrap from the earlier benchmark's first
        # recorded endpoint (block 21) when computing the forecast label.
        start = HISTORY if first == END else first - 1
        sample = path[start:last].copy()
        sample[:, 2] = np.unwrap(sample[:, 2])
        offset = first - 1 - start
        return o.relative(sample[None, offset + 1 :], sample[None, offset])[0].astype(
            "f4"
        )

    data = dict(
        request=requests,
        gyro=np.array(turns, "f4"),
        images=np.stack([r.solutions for r in reports]),
        quality=np.stack([r.quality for r in reports]),
        past=relative(HISTORY, END),
        privileged=np.asarray(measured, "f4"),
        path=relative(END, STEPS),
    )
    row = dict(
        index=i,
        drive=index,
        appearance=camera.condition,
        gaps=list(missing),
        settings=digest(canonical(asdict(camera.optical))),
        photos=V.identify(photos),
        physics=V.identify((requests, path)),
        errors=V.identify((noise.up, noise.gyro)),
    )
    return row, data


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("parts", choices=PARTS, nargs="+")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    for name in a.parts:
        key = Index.make(name, a.pilot)
        repo = repository(a.output, name, pilot=a.pilot)
        result = repo.publish(
            lambda i: simulate(key, i),
            verify=a.verify,
            progress=lambda n, t: print(name, n, key.count, round(t, 1), flush=True),
        )
        print(name, result, flush=True)


if __name__ == "__main__":
    main()
