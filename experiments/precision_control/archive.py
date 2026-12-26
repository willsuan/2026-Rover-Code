"""Generate exact matched physical runs, or require an independent byte-for-byte repeat."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import cv2
import mujoco
import numpy as np

from camera_tracking import archive as camera
from ground_motion import inputs, model as ground_model, observer as ground
from precision_motion import dataset, direct, fusion, observed
from rover_replay.records import digest
from study_io import blocks, driving, opencv
from visual_motion.reacquire import fast_audit

from . import reader, simulate
from .simulate import PARTS, CLOCK, S


# Identity of the separately confirmed result that triggered this comparison.
VERDICT = "fb0ad33c558da448ed6615e44790a3db3f5629c13fdb5a3eb920fb72feabf73d"
SEEDS = {False: (872041, 872053), True: (872033, 872037)}
FIELDS = {
    "up": ("f8", (3,)),
    "gyro": ("f8", (S.TICKS + 1, 3)),
    "estimate": ("f8", (CLOCK, 3)),
    "motion": ("f4", (CLOCK - 1, 3)),
    "received": ("?", (CLOCK,)),
    "supported": ("?", (CLOCK - 1,)),
    "pixels": ("u1", (CLOCK, 32)),
    "offers": ("u1", (32,)),
    "predictions": ("u1", (32,)),
}


def code():
    import _corridor_sweep
    import _stereo_preview

    return (
        camera.code()
        | dataset.code(
            reader,
            simulate,
            simulate.glare,
            opencv,
            reader.precision,
            reader.profile,
            reader.keyframe,
            reader.earlier,
            reader.progress,
            reader.dual,
            reader.native,
            inputs,
            ground_model,
            ground,
            direct,
            fusion,
            observed,
            _corridor_sweep,
            _stereo_preview,
        )
        | {
            __name__.replace("__main__", "precision_control.archive"): digest(
                Path(__file__).read_bytes()
            )
        }
    )


def recipe(part, bank, pilot):
    if part not in PARTS or type(pilot) is not bool or not bank.settings.native:
        raise ValueError("invalid precision control archive")
    reader.models()
    return dict(
        format="precision-control-1",
        scope="synthetic",
        pilot=pilot,
        part=part,
        groups=2 if pilot else PARTS[part],
        chunk=2 if pilot else 4,
        seed=SEEDS[pilot][part == "ordinary"],
        settings=asdict(bank.settings),
        arms=list(reader.ARMS),
        prior_verdict=VERDICT,
        profiles=dict(
            precision=reader.profile.POSE,
            targeted=reader.progress.PROFILE,
            keyframe=reader.earlier.PROFILE,
            local=reader.local_motion.PROFILE,
            incumbent=reader.legacy.PROFILE,
        ),
        protocol=digest(Path(__file__).with_name("PROTOCOL.md").read_bytes()),
        versions=dict(
            numpy=np.__version__, mujoco=mujoco.mj_versionString(), **opencv.verify()
        ),
        code=code(),
        alignment=fast_audit.inputs(),
    )


def paired_prefix(raw):
    """All arms share a fixture. Equal issued prefixes must yield equal physics."""
    for a, b in combinations(range(len(reader.ARMS)), 2):
        diffs = np.flatnonzero((raw["commands"][a] != raw["commands"][b]).any(1))
        end = int(diffs[0]) if len(diffs) else S.TICKS
        n = end // S.BLOCK + 1
        if end < S.BLOCK * S.route.INTERVALS:
            raise ValueError("unequal open-loop launch")
        for field in ("poses", "gyro", "tilt", "belly"):
            if not np.array_equal(raw[field][a, : end + 1], raw[field][b, : end + 1]):
                raise ValueError("unequal physical prefix " + field)
        shared = raw["received"][a, :n] & raw["received"][b, :n]
        if not np.array_equal(
            raw["peak"][a, :end], raw["peak"][b, :end]
        ) or not np.array_equal(
            raw["pixels"][a, :n][shared], raw["pixels"][b, :n][shared]
        ):
            raise ValueError("unequal solver or image prefix")


def validate(raw, n):
    driving.validate({k: v for k, v in raw.items() if k not in FIELDS}, n, reader.ARMS)
    for name, (dtype, shape) in FIELDS.items():
        x = raw[name]
        if (
            x.shape != (n, len(reader.ARMS), *shape)
            or x.dtype != np.dtype(dtype)
            or not np.isfinite(x).all()
        ):
            raise ValueError("corrupt tracking evidence " + name)
    if (
        not (raw["up"] == raw["up"][:, :1]).all()
        or not (raw["estimate"][:, :, 0] == raw["estimate"][:, :1, 0]).all()
        or not np.array_equal(raw["received"], raw["pixels"].any(-1))
        or (raw["supported"] & ~raw["received"][:, :, 1:]).any()
    ):
        raise ValueError("unpaired origin or invalid camera observation")
    for i in range(n):
        paired_prefix({k: v[i] for k, v in raw.items()})


def produce(config, bank, index):
    part = config["part"]
    c, opt, start, noise = simulate.scenario(config["seed"], part, index, bank)
    evidence = {}
    views = {}

    def trial(arm):
        result = simulate.drive(c, opt, start, noise, part, arm)
        views[arm] = result.views
        evidence[arm] = result.evidence
        return result.run

    row, data = driving.collect(c, index, reader.ARMS, trial)
    row.update(
        views=views,
        lost=list(opt.lost),
        optics=asdict(opt.exposure),
        texture=opt.seed,
        perturbations=S.S.identify(noise),
    )
    data.update({k: np.stack([evidence[a][k] for a in reader.ARMS]) for k in FIELDS})
    return row, data


def source(root, part, bank, pilot=False):
    return blocks.Archive(root / part, recipe(part, bank, pilot), validate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if len(set(args.parts)) != len(args.parts):
        parser.error("duplicate panel")
    opencv.serial()
    cv2.setRNGSeed(30)
    bank = S.setup(True)
    for part in args.parts:
        repo = source(args.out, part, bank, args.pilot)
        count = repo.recipe["groups"]
        key = repo.publish(
            lambda i: produce(repo.recipe, bank, i),
            verify=args.verify,
            progress=lambda n, t: print(part, n, count, round(t, 2), flush=True),
        )
        print(part, key, flush=True)


if __name__ == "__main__":
    main()
