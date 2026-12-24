"""Precompute candidate registrations, separate from model development and scoring."""

from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np

from ground_motion import plane, rig_check
from rover_replay.records import digest
from rover_replay import local_motion
from study_io import blocks
from .. import profile
from . import alignment, data, features as F, metric, prefix, spectrum


def identity():
    files = (
        alignment,
        F,
        metric,
        prefix,
        spectrum,
        plane,
        rig_check,
        profile,
        local_motion,
    )
    return dict(
        camera=profile.PROFILE,
        local=local_motion.PROFILE,
        cache=digest(Path(__file__).read_bytes()),
        implementation={
            m.__name__: digest(Path(m.__file__).read_bytes()) for m in files
        },
    )


def validate(x, n):
    schema = {
        "prior": (2,),
        "early": (3, 2),
        "spectral": (2, F.COUNTS["context"]),
        "supported": (2,),
        "accepted": (2,),
        "changes": (2, 3),
    }
    if set(x) != set(schema):
        raise ValueError("unexpected registration fields")
    for k, shape in schema.items():
        a = x[k]
        if (
            a.shape != (n, *shape)
            or a.dtype != (bool if k in ("supported", "accepted") else float)
            or not np.isfinite(a).all()
        ):
            raise ValueError("invalid registration " + k)
    if (
        np.any(x["accepted"] & ~x["supported"])
        or np.max(abs(x["spectral"][:, :, :2])) > metric.RES * metric.RADIUS + 1e-10
        or np.max(abs(x["early"])) > metric.RES * metric.RADIUS + 1e-10
    ):
        raise ValueError("empty or out-of-grid match")


def repository(source, root):
    recipe = source.recipe
    spec = dict(
        format="gap-images-1",
        scope="synthetic",
        part=recipe["part"],
        groups=recipe["groups"],
        chunk=recipe["chunk"],
        pilot=recipe["pilot"],
        input=source.inventory()[1],
        **identity(),
    )
    return blocks.Archive(root / recipe["part"], spec, validate)


def observations(x):
    return prefix.from_record(
        **{k: x[k] for k in ("index", "commands", "gyro", "up", "images")}
    )


def publish(directory, root, part, *, pilot=False, verify=False, progress=None):
    source = data.repository(directory, part, pilot)
    dest = repository(source, root)
    iterator = source.read()

    def produce(i):
        row, x = next(iterator)
        while row["index"] < i:
            row, x = next(iterator)
        if row["index"] != i:
            raise ValueError("input order")
        e = observations(x)
        result = F.measure(e)
        return dict(index=i, status=result.status, views=row["views"]), dict(
            prior=e.prior, **result.arrays()
        )

    return dest.publish(produce, verify=verify, progress=progress)


def read(directory, root, part, *, pilot=False):
    source = data.repository(directory, part, pilot)
    cached = repository(source, root)
    records = []
    arrays = []
    for (row, x), (other, a) in zip(source.read(), cached.read(), strict=True):
        if (
            other["index"] != row["index"]
            or other["views"] != row["views"]
            or other["status"] not in F.PROJECTIONS
            or x["index"][1] - x["index"][0] != row["skip"] + 1
        ):
            raise ValueError("different exposures")
        records.append(dict(**row, status=other["status"]))
        arrays.append(dict(**a, truth=x["truth"]))
    values = {k: np.stack([a[k] for a in arrays]) for k in arrays[0]}
    return records, values, cached.inventory()[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("parts", nargs="+", choices=tuple(data.SIZES))
    for name in ("verify", "pilot"):
        p.add_argument("--" + name, action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    for part in args.parts:

        def report(n, t):
            if args.pilot or n % 128 == 0:
                print(f"{part} {n} in {t:.1f}s", flush=True)

        print(
            part,
            publish(
                args.directory,
                args.root,
                part,
                pilot=args.pilot,
                verify=args.verify,
                progress=report,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
