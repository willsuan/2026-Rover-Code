"""Generate fresh, paired closed-loop histories and require exact process repeats."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from rover_replay.records import digest
from study_io import blocks, driving, opencv

from .. import archive as previous
from . import predict, sensor, drive
from .drive import ARMS, PARTS, S

EXTRA = {k: (v.dtype, v.shape) for k, v in drive.blank().items()}


def recipe(part, bank, pilot):
    if part not in PARTS or type(pilot) is not bool:
        raise ValueError("invalid outage panel")
    base = previous.recipe(drive.original(part), bank, pilot)
    if pilot:
        seed = 874009 if part == "ordinary" else 874003
    else:
        seed = {"ordinary": 874043, "repeat": 874031}.get(part, 874019)
    modules = (
        predict,
        sensor,
        drive,
        predict.R,
        predict.window,
        sensor.observer,
        sensor.accelerated,
        sensor.bundle,
        sensor.features,
        sensor.metric,
        sensor.spectrum,
    )
    code = {m.__name__: digest(Path(m.__file__).read_bytes()) for m in modules}
    code["precision_control.hybrid.archive"] = digest(Path(__file__).read_bytes())
    return dict(
        base,
        format="precision-gap-1",
        part=part,
        groups=2 if pilot else PARTS[part],
        offset=2 if pilot and part == "repeat" else 0,
        arms=list(ARMS),
        seed=seed,
        code=base["code"] | code,
        profiles=base["profiles"] | {"return": sensor.bundle.PROFILE},
        previous_protocol=base["protocol"],
        protocol=digest(Path(__file__).with_name("PROTOCOL.md").read_bytes()),
    )


def first(a, b):
    z = np.flatnonzero((a != b).any(1))
    return int(z[0]) if len(z) else None


def clock(x, a, b):
    """No effect on an issued request before a completed causal input differs."""
    changed = first(x["commands"][a], x["commands"][b])
    if changed is None:
        return None
    pose = first(x["estimate"][a], x["estimate"][b])
    speed = first(x["motion"][a], x["motion"][b])
    available = min(
        pose if pose is not None else 83,
        speed + 1 if speed is not None else 83,
    )
    if (
        changed % S.BLOCK
        or changed >= S.BLOCK * S.route.MOVING
        or changed < S.BLOCK * 2 * ((available + 1) // 2)
    ):
        raise ValueError("different requests before a completed estimator update")
    return changed


def matched(x):
    for field in ("up", "received"):
        if not (x[field] == x[field][:1]).all():
            raise ValueError("unmatched origin or receipts")
    live = x["received"][:, 1:] & x["received"][:, :-1]
    if (
        not (x["estimate"][:, 0] == x["estimate"][:1, 0]).all()
        or not np.array_equal(x["received"], x["pixels"].any(-1))
        or (x["supported"] & ~live).any()
        or (x["forecast"] & live).any()
        or not np.array_equal(x["native"][:, :, 1:], x["motion"][:, :, 1:])
        or not np.array_equal(x["native"][~x["forecast"]], x["motion"][~x["forecast"]])
    ):
        raise ValueError("invalid optical clock or replaced adjacent speed")
    if (live.all() or not x["received"].any()) and any(
        not (v == v[:1]).all() for v in x.values()
    ):
        raise ValueError("motion changed without an eligible lost interval")
    for a, b in combinations(range(len(ARMS)), 2):
        changed = clock(x, a, b)
        end = changed if changed is not None else S.TICKS
        n = end // S.BLOCK
        for field in (
            "gyro",
            "poses",
            "low",
            "belly",
            "tilt",
            "peak",
            "pixels",
            "native",
            "supported",
        ):
            if field in ("native", "supported"):
                stop = n
            elif field == "pixels":
                stop = n + 1
            else:
                stop = end if field == "peak" else end + 1
            if not np.array_equal(x[field][a, :stop], x[field][b, :stop]):
                raise ValueError("unmatched physical or optical prefix " + field)
        if sensor.METHODS[ARMS[a]][0] == sensor.METHODS[ARMS[b]][0]:
            for key in ("motion", "forecast"):
                if not np.array_equal(x[key][a, :n], x[key][b, :n]):
                    raise ValueError("different matched speed estimates")


def validate(raw, n):
    fields = previous.FIELDS | EXTRA
    driving.validate({k: v for k, v in raw.items() if k not in fields}, n, ARMS)
    for key, (dtype, shape) in fields.items():
        v = raw[key]
        if (
            v.shape != (n, len(ARMS), *shape)
            or v.dtype != np.dtype(dtype)
            or not np.isfinite(v).all()
        ):
            raise ValueError("invalid optical evidence " + key)
    for i in range(n):
        matched({k: v[i] for k, v in raw.items()})


def produce(config, bank, index):
    part = config["part"]
    source = index + config["offset"]
    c, opt, start, noise = drive.scenario(config["seed"], part, source, bank)
    samples = {}

    def trial(name):
        samples[name] = drive.drive(c, opt, start, noise, part, name)
        return samples[name].run

    row, x = driving.collect(c, index, ARMS, trial)
    row.update(
        source=source,
        views={k: v.views for k, v in samples.items()},
        lost=list(opt.lost),
        optics=asdict(opt.exposure),
        texture=opt.seed,
        perturbations=S.S.identify(noise),
    )
    x.update(
        {
            k: np.stack([samples[a].evidence[k] for a in ARMS])
            for k in previous.FIELDS | EXTRA
        }
    )
    return row, x


def source(root, part, bank, pilot=False):
    return blocks.Archive(root / part, recipe(part, bank, pilot), validate)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if len(set(args.parts)) != len(args.parts):
        p.error("duplicate outage panel")
    opencv.serial()
    cv2.setRNGSeed(30)
    bank = S.setup(True)
    for part in args.parts:
        repo = source(args.out, part, bank, args.pilot)
        n = repo.recipe["groups"]
        key = repo.publish(
            lambda i: produce(repo.recipe, bank, i),
            verify=args.verify,
            progress=lambda k, t: print(part, k, n, round(t, 2), flush=True),
        )
        print(part, key, flush=True)


if __name__ == "__main__":
    main()
