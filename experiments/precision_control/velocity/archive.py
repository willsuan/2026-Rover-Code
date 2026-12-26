"""Matched draws and exact repeats for the separately registered velocity test."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from rover_replay.records import digest
from study_io import blocks, driving, opencv

from .. import archive as parent, simulate
from . import correction, drive
from .drive import ARMS, PARTS, S

EXTRA = {k: (v.dtype, v.shape) for k, v in drive.blank().items()}


def recipe(part, bank, pilot):
    if part not in PARTS or type(pilot) is not bool:
        raise ValueError("invalid velocity panel")
    base = parent.recipe("combined" if part == "repeat" else part, bank, pilot)
    if pilot:
        seed = 873233 if part == "ordinary" else 873229
    else:
        seed = {"ordinary": 873263, "repeat": 873271}.get(part, 873251)
    sources = {
        m.__name__: digest(Path(m.__file__).read_bytes()) for m in (correction, drive)
    }
    sources["precision_control.velocity.archive"] = digest(Path(__file__).read_bytes())
    return dict(
        base,
        format="precision-velocity-1",
        part=part,
        groups=2 if pilot else PARTS[part],
        offset=2 if pilot and part == "repeat" else 0,
        seed=seed,
        arms=list(ARMS),
        code=base["code"] | sources,
        protocol=digest((Path(__file__).parent.parent / "VELOCITY.md").read_bytes()),
        previous_protocol=base["protocol"],
    )


def matched(x):
    """Same physical inputs until the first difference in issued requests."""
    if (
        not (x["up"] == x["up"][:1]).all()
        or not (x["estimate"][:, 0] == x["estimate"][:1, 0]).all()
        or not np.array_equal(x["received"], x["pixels"].any(-1))
        or (x["supported"] & ~x["received"][:, 1:]).any()
    ):
        raise ValueError("invalid common camera or attitude")
    for a, b in combinations(range(len(ARMS)), 2):
        diffs = np.flatnonzero((x["commands"][a] != x["commands"][b]).any(1))
        end = int(diffs[0]) if len(diffs) else S.TICKS
        if end < 2 * S.BLOCK:
            raise ValueError("different launch requests")
        count = end // S.BLOCK
        for name in ("poses", "gyro", "tilt", "low", "belly", "peak"):
            r = end if name == "peak" else end + 1
            if not np.array_equal(x[name][a, :r], x[name][b, :r]):
                raise ValueError("unmatched prefix " + name)
        shared = (x["received"][a] & x["received"][b])[: count + 1]
        images = x["pixels"][:, : count + 1]
        if not np.array_equal(images[a, shared], images[b, shared]):
            raise ValueError("different sensor realization at equal state")
        if b <= ARMS.index("precision"):
            for name in ("estimate", "supported", "received"):
                r = count if name == "supported" else count + 1
                if not np.array_equal(x[name][a, :r], x[name][b, :r]):
                    raise ValueError("different position reader")
            prior = "motion" if ARMS[b] == "precision" else "prior"
            if not np.array_equal(x["prior"][a, :count], x[prior][b, :count]):
                raise ValueError("different base velocities")


def validate(raw, n):
    fields = parent.FIELDS | EXTRA
    driving.validate({k: v for k, v in raw.items() if k not in fields}, n, ARMS)
    for name, (dtype, shape) in fields.items():
        x = raw[name]
        if (
            x.shape != (n, len(ARMS), *shape)
            or x.dtype != np.dtype(dtype)
            or not np.isfinite(x).all()
        ):
            raise ValueError("invalid velocity evidence " + name)
    for key, value in drive.blank().items():
        if not np.all(raw[key][:, len(correction.METHODS) :] == value):
            raise ValueError("correction attached to an unmodified control")
    for j in range(n):
        matched({k: v[j] for k, v in raw.items()})


def produce(config, bank, index):
    part = config["part"]
    base = "combined" if part == "repeat" else part
    source = index + config["offset"]
    c, opt, start, noise = simulate.scenario(config["seed"], base, source, bank)
    samples = {}

    def trial(name):
        samples[name] = drive.drive(c, opt, start, noise, part, name)
        return samples[name].run

    row, data = driving.collect(c, index, ARMS, trial)
    row.update(
        source=source,
        views={k: s.views for k, s in samples.items()},
        lost=list(opt.lost),
        optics=asdict(opt.exposure),
        texture=opt.seed,
        perturbations=S.S.identify(noise),
    )
    data.update(
        {
            k: np.stack([samples[a].evidence[k] for a in ARMS])
            for k in parent.FIELDS | EXTRA
        }
    )
    return row, data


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
        p.error("duplicate velocity panel")
    opencv.serial()
    cv2.setRNGSeed(30)
    bank = S.setup(True)
    for part in args.parts:
        store = source(args.out, part, bank, args.pilot)
        count = store.recipe["groups"]
        key = store.publish(
            lambda i: produce(store.recipe, bank, i),
            verify=args.verify,
            progress=lambda n, t: print(part, n, count, round(t, 2), flush=True),
        )
        print(part, key, flush=True)


if __name__ == "__main__":
    main()
