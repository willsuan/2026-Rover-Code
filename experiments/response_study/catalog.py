"""Bounded replayable archives of flat-response observations and references."""

from __future__ import annotations
from dataclasses import dataclass
import argparse
import io
from pathlib import Path
from time import perf_counter

import numpy as np

from rover_dynamics import episodes, observations as o
from rover_replay import drive
from rover_replay.records import canonical, digest, natural, parse, seal
from terrain_forecast.corpus import chunks
from . import drives

SHAPES = dict(request=(50, 2), rate=(50, 6), twist=(50, 3), path=(30, 3))


@dataclass(frozen=True)
class Response:
    path: np.ndarray
    velocity: np.ndarray
    encoder: np.ndarray

    def take(self, ids):
        return Response(self.path[ids], self.velocity[ids], self.encoder[ids])


@dataclass(frozen=True)
class Window:
    query: o.Query
    target: Response
    manifest: str
    split: str

    def take(self, ids):
        return Window(
            self.query.take(ids), self.target.take(ids), self.manifest, self.split
        )


def recipe(seed, part, n, chunk):
    from mujoco import mj_versionString

    if part not in drives.NAMES:
        raise ValueError("response split")
    paths = [Path(drive.__file__), Path(__file__), Path(drives.__file__)]
    paths.extend(
        Path(episodes.__file__).with_name(k)
        for k in (
            "scene.py",
            "run.py",
            "episodes.py",
            "observations.py",
            "snapshot.py",
            "placeholder.json",
        )
    )
    return dict(
        format="drive-variation-1",
        scope="synthetic",
        seed=natural(seed, 0, 2**32 - 1),
        part=part,
        groups=natural(n, 1, drives.NAMES[part][0]),
        chunk=natural(chunk, 1, 256),
        code={p.name: digest(p.read_bytes()) for p in paths},
        physics=mj_versionString(),
        numpy=np.__version__,
    )


def check(a, n):
    if set(a) != set(SHAPES) or any(
        v.shape != (n, *SHAPES[k]) or v.dtype != np.float32 or not np.isfinite(v).all()
        for k, v in a.items()
    ):
        raise ValueError("flat response fields")
    if (
        a["request"][:, -10:].any()
        or np.max(abs(a["request"])) > 0.95001
        or np.max(abs(a["rate"])) > 20.0
        or np.max(abs(a["twist"])) > 8.0
        or np.max(abs(a["path"])) > 16.0
    ):
        raise ValueError("flat response range")


def decode(blob, n):
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        a = dict(z)
    check(a, n)
    return a


def simulate(spec, first, n):
    items = [
        drives.simulate(spec["seed"], spec["part"], k) for k in range(first, first + n)
    ]
    batch = {k: np.stack([r[k] for r in items]) for k in SHAPES}
    check(batch, n)
    buf = io.BytesIO()
    np.savez_compressed(buf, **batch)
    return buf.getvalue()


def build(root, spec, *, verify=False, progress=None):
    dest = Path(root) / spec["part"]
    if spec != recipe(spec["seed"], spec["part"], spec["groups"], spec["chunk"]):
        raise ValueError("wrong simulation recipe")

    def publish(path, value):
        if verify:
            if path.read_bytes() != value:
                raise ValueError("response replay mismatch " + path.name)
        else:
            seal(path, value)

    metadata = canonical(spec)
    publish(dest / "recipe.json", metadata)
    rows = []
    start = perf_counter()
    for first, n, name in chunks(spec):
        path = dest / name
        entry = path.with_suffix(".json")
        if verify or not entry.exists():
            blob = simulate(spec, first, n)
            publish(path, blob)
        else:
            blob = path.read_bytes()
            decode(blob, n)
        row = dict(
            first=first, n=n, name=name, data=digest(blob), source=digest(metadata)
        )
        publish(entry, canonical(row))
        rows.append(row)
        if progress:
            progress(
                f"{spec['part']} {first + n}/{spec['groups']} in {perf_counter() - start:.1f}s"
            )
    manifest = canonical(dict(spec=spec, rows=rows))
    publish(dest / "manifest.json", manifest)
    return digest(manifest)


def read(root, part):
    if part not in drives.NAMES:
        raise ValueError("response split")
    dest = Path(root) / part
    manifest = (dest / "manifest.json").read_bytes()
    index = parse(manifest)
    spec = index["spec"]
    meta = canonical(spec)
    if (
        spec != recipe(spec["seed"], part, spec["groups"], spec["chunk"])
        or meta != (dest / "recipe.json").read_bytes()
        or canonical(index) != manifest
    ):
        raise ValueError("changed flat response recipe")
    arrays = {k: np.empty((spec["groups"], *s), np.float32) for k, s in SHAPES.items()}
    for row, (first, n, name) in zip(index["rows"], chunks(spec), strict=True):
        path = dest / name
        blob = path.read_bytes()
        wanted = dict(
            first=first, n=n, name=name, data=digest(blob), source=digest(meta)
        )
        if row != wanted or path.with_suffix(".json").read_bytes() != canonical(wanted):
            raise ValueError("response chunk identity")
        for k, v in decode(blob, n).items():
            arrays[k][first : first + n] = v
    x = arrays
    q = o.Query(
        o.History(x["request"][:, :20], x["rate"][:, :20], x["twist"][:, :20, 2]),
        x["request"][:, 20:],
    )
    q.validate()
    return Window(
        q,
        Response(x["path"], x["twist"][:, 20:], x["rate"][:, 20:]),
        digest(manifest),
        part,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("parts", choices=drives.NAMES, nargs="+")
    p.add_argument("--seed", type=int, default=drives.SEED)
    p.add_argument("--count", type=int)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for part in a.parts:
        n = a.count if a.count is not None else drives.NAMES[part][0]
        print(
            build(
                a.out,
                recipe(a.seed, part, n, a.chunk),
                verify=a.verify,
                progress=lambda s: print(s, flush=True),
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
