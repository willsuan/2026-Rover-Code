"""Materialize compact optical measurements and separate complete pose labels."""

from __future__ import annotations
import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np
from rover_replay.records import natural, digest
from rover_dynamics import (
    episodes,
    observations,
    scene as fixture,
    snapshot,
    run,
    scores,
)
from stereo_quality import data
from stereo_odometry import sparse, motion, refine
from terrain_forecast import sensor
from study_io import blocks
from wheel_localization import signals
from . import scene as S, render, imu, photometric, geometry, optical

SEED = 681193
PILOT = 80933


def dependencies():
    imports = (
        episodes,
        observations,
        fixture,
        snapshot,
        run,
        scores,
        data,
        sparse,
        motion,
        refine,
        sensor,
        blocks,
        signals,
        S,
        render,
        imu,
        photometric,
        geometry,
        optical,
    )
    sources = {m.__name__: digest(Path(m.__file__).read_bytes()) for m in imports}
    sources["archive"] = digest(Path(__file__).read_bytes())
    sources["vehicle"] = digest(
        (Path(snapshot.__file__).parent / "placeholder.json").read_bytes()
    )
    return sources


def spec(part, n, chunk, seed):
    if part not in S.SIZES:
        raise ValueError("imaging condition")
    return dict(
        format="stereo-displacement-1",
        scope="synthetic",
        part=part,
        groups=natural(n, 1, S.SIZES[part]),
        chunk=natural(chunk, 1, 16),
        seed=natural(seed, 0, 2**32 - 1),
        versions=dict(
            numpy=np.__version__,
            opencv=cv2.__version__,
            mujoco=mujoco.mj_versionString(),
        ),
        solvers=list(optical.SOLVERS),
        code=dependencies(),
    )


def validate(x, n):
    expected = dict(
        raw=(signals.COLUMNS,),
        images=(len(optical.SOLVERS), optical.WIDTH),
        quality=(optical.QUALITY,),
        truth=(3,),
    )
    if set(x) != set(expected):
        raise ValueError("optical fields")
    for key, dims in expected.items():
        v = x[key]
        if (
            v.dtype != np.float32
            or v.shape != (n, S.COUNT, *dims)
            or not np.isfinite(v).all()
        ):
            raise ValueError("measurement shape " + key)
    image = x["images"]
    ok = image[..., 0]
    if (
        not np.isin(ok, [0.0, 1.0]).all()
        or image[ok == 0].any()
        or np.any(np.abs(image[..., 1:3]) > 1.55)
        or (image[..., 4:10] < 0.0).any()
        or np.any(image[..., 5] < 12 * ok)
        or np.any(image[..., 6] < 8 * ok)
        or (image[..., 5] > image[..., 4]).any()
        or (image[..., 6] > image[..., 5]).any()
        or (ok[:, :, 3] > ok[:, :, 2]).any()
    ):
        raise ValueError("invalid optical support")
    signals.Evidence.select(x["raw"], "six")


def repository(root, part, *, pilot=False):
    seed, n, chunk = (PILOT, 3, 2) if pilot else (SEED, S.SIZES[part], 8)
    return blocks.Archive(root / part, spec(part, n, chunk, seed), validate)


def produce(repo, i):
    c = S.draw(repo.recipe["seed"], repo.recipe["part"], i)
    return S.scene(c)


def read(repo):
    rows = []
    cols = {}
    for info, arrays in repo.read():
        c = S.draw(repo.recipe["seed"], repo.recipe["part"], info["index"])
        if (
            c.kind != info["kind"]
            or c.condition != info["optical"]
            or list(c.dropped) != info["gaps"]
            or digest(arrays["raw"].tobytes()) != info["rates"]
            or set(info["reasons"]) != set(optical.SOLVERS)
        ):
            raise ValueError("mispaired rates or optics")
        flags = arrays["images"][:, :, 0]
        for j, k in enumerate(optical.SOLVERS):
            if sum(info["reasons"][k].values()) != int((flags[:, j] == 0).sum()):
                raise ValueError("missing refusals")
        for j in c.dropped:
            if flags[max(0, j - 1) : j + 1].any():
                raise ValueError("motion across a missing exposure")
        rows.append(info)
        for k, v in arrays.items():
            cols.setdefault(k, []).append(v)
    return rows, {k: np.stack(v) for k, v in cols.items()}


def paired(reference, other):
    a, x = reference
    b, y = other
    if not all(np.array_equal(x[k], y[k]) for k in ("raw", "truth")) or any(
        r["physics"] != s["physics"]
        or r["index"] != s["index"]
        or r["kind"] != s["kind"]
        for r, s in zip(a, b, strict=True)
    ):
        raise ValueError("different mechanical or inertial records")


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parts", choices=S.SIZES, nargs="+")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for part in a.parts:
        repo = repository(a.root, part, pilot=a.pilot)
        n = repo.recipe["groups"]
        key = repo.publish(
            lambda i: produce(repo, i),
            verify=a.verify,
            progress=lambda k, t: print(f"{part} {k}/{n} after {t:.2f}s", flush=True),
        )
        read(repo)
        print(part, key, flush=True)


if __name__ == "__main__":
    main()
