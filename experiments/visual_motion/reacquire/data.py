"""Two actual simulated exposures and the prefix available when vision returns."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import argparse

import cv2
import numpy as np

from rover_replay.records import digest, natural
from study_io import blocks
from .. import archive, scene as S

SEED = 986621
PILOT = 986627
TICKS = 5 * (26 + 13)
SIZES = {
    "fit": 4096,
    "dev": 512,
    "test": 1024,
    "dust": 512,
    "bands": 512,
    "soft": 512,
    "mount": 512,
    "blank": 512,
    "short": 512,
    "long": 512,
}
PIXELS = (2, 2, *S.MOUNT.calibration.shape)


def draw(seed, part, index):
    natural(index, 0, SIZES[part] - 1)
    source = (
        "fit0"
        if part == "fit"
        else "dev"
        if part == "dev"
        else part
        if part in ("dust", "bands", "soft")
        else "compound"
    )
    c = S.draw(seed, source, index)
    key = 1 if part == "fit" else 2 if part == "dev" else 3
    rng = np.random.default_rng([seed, index, key, 584517])
    first = int(rng.integers(5, 27))
    skipped = (
        int(rng.integers(1, 13)) if key < 3 else {"short": 1, "long": 12}.get(part, 8)
    )
    if part == "mount":
        m = c.optical.mount
        changed = replace(
            m,
            pitch=m.pitch + 0.042,
            roll=m.roll - 0.026,
            vertical_m=m.vertical_m + 0.048,
        )
        c = replace(c, optical=replace(c.optical, mount=changed))
    return c, first, first + skipped + 1


def acquire(case, start, end):
    """Stop acquisition after the second exposure. Never render missing frames."""
    event = case.event()
    rig = S.Rig(event.scene, S.Motor(**event.motor))
    rig.reset()
    renderer = S.R.Renderer(case.texture, case.optical)
    offset = S.noise(case.errors)
    up = rig.data.body("base_link").xmat.reshape(3, 3)[2].copy() + offset.up
    gyro = np.zeros((TICKS + 1, 3))
    gyro[0] = rig.data.qvel[3:6] + offset.gyro[0]
    commands = np.zeros((TICKS, 2))
    commands[: end * 5] = event.actions[: end * 5]
    poses = []
    images = []
    for k, u in enumerate(commands[: end * 5], 1):
        state = rig.tick(*map(float, u))
        gyro[k] = rig.data.qvel[3:6] + offset.gyro[k]
        if k in (start * 5, end * 5):
            frame = renderer.capture(rig, k // 5)
            images.append(np.stack((frame.left, frame.right)))
            poses.append(state.pose)
    truth = S.relative(np.array(poses[1:])[None], poses[0][None])[0, 0, :2]
    return dict(
        index=np.array([start, end], dtype="i4"),
        commands=commands,
        up=up,
        gyro=gyro,
        images=np.stack(images),
        truth=truth,
    )


def produce(recipe, i):
    part = recipe["part"]
    case, start, end = draw(recipe["seed"], part, i)
    x = acquire(case, start, end)
    if part == "blank":
        x["images"].fill(128)
    return dict(
        index=i,
        kind=case.kind,
        skip=end - start - 1,
        motion=S.identify([x[k] for k in ("index", "commands", "gyro", "up", "truth")]),
        views=S.identify(x["images"]),
    ), x


def validate(x, n):
    schema = dict(
        index=((2,), "i4"),
        commands=((TICKS, 2), "f8"),
        up=((3,), "f8"),
        gyro=((TICKS + 1, 3), "f8"),
        images=(PIXELS, "u1"),
        truth=((2,), "f8"),
    )
    if set(x) != set(schema):
        raise ValueError("unexpected gap fields")
    for name, (shape, dtype) in schema.items():
        a = x[name]
        if (
            a.shape != (n, *shape)
            or a.dtype != np.dtype(dtype)
            or not np.isfinite(a).all()
        ):
            raise ValueError("gap field " + name)
    start, end = x["index"].T
    if (
        np.any(start < 5)
        or np.any(start > 26)
        or np.any(end - start < 2)
        or np.any(end - start > 13)
        or np.max(abs(x["commands"])) > 1.20001
        or np.max(abs(x["gyro"])) > 20
        or np.any(x["commands"][np.arange(TICKS) >= 5 * end[:, None]])
        or np.any(x["gyro"][np.arange(TICKS + 1) > 5 * end[:, None]])
    ):
        raise ValueError("invalid acquisition prefix")


def repository(root, part, pilot=False):
    config = archive.spec("test", 1, 1, PILOT if pilot else SEED)
    config.pop("solvers")
    config["code"]["gap_data"] = digest(Path(__file__).read_bytes())
    config.update(
        format="gap-observations-1",
        part=part,
        pilot=pilot,
        groups=(48 if part == "fit" else 16) if pilot else SIZES[part],
        chunk=8 if pilot else 32,
    )
    return blocks.Archive(root / part, config, validate)


def generate(root, parts, *, pilot=False, verify=False, progress=None):
    cv2.setNumThreads(1)
    for part in parts:
        repo = repository(root, part, pilot)

        def report(count, duration):
            if progress and (pilot or count % 128 == 0):
                progress(f"{part} {count} in {duration:.1f}s")

        key = repo.publish(
            lambda i: produce(repo.recipe, i), verify=verify, progress=report
        )
        if progress:
            progress(f"{part} {key}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parts", nargs="+", choices=tuple(SIZES))
    for name in ("verify", "pilot"):
        p.add_argument("--" + name, action="store_true")
    generate(**vars(p.parse_args()), progress=lambda x: print(x, flush=True))


if __name__ == "__main__":
    main()
