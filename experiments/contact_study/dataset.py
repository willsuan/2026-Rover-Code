"""Precompute a frozen planner's observations, independent of event labels."""

from __future__ import annotations

from dataclasses import dataclass, fields
import argparse
import io
from pathlib import Path
import re
import time

import numpy as np

from rover_dynamics.observations import History
from rover_replay.records import canonical, digest, natural, parse, seal
from terrain_forecast import observer
from . import evidence, corpus

PARTS = (*corpus.PARTITIONS, "substitute", "masked", "blank")


def origin(part):
    if part not in PARTS:
        raise ValueError("contact observation split")
    return "test" if part not in corpus.PARTITIONS else part


def measured(batch, part, i):
    origin(part)
    if part == "substitute":
        return batch["substitute"][i]
    frame = batch["disparity"][i]
    if part == "masked":
        frame = frame.copy()
        width = frame.shape[1]
        frame[:, width // 4 : 3 * width // 4] = 0
    elif part == "blank":
        return np.zeros_like(frame)
    return frame


def one(planner, batch, part, i):
    # No sample after the observation boundary is passed into the observer.
    h = History(*(batch[k][i : i + 1] for k in ("past", "encoder", "gyro")))
    return planner.inspect(h, measured(batch, part, i), batch["plans"][i])


@dataclass(frozen=True)
class Data:
    timeline: np.ndarray  # [scene,plan,time,side,features]
    scores: np.ndarray
    endpoints: np.ndarray
    coverage: np.ndarray
    observed: np.ndarray
    truth: np.ndarray  # endpoints measured by the simulator
    event: np.ndarray  # first integration contact interval, 20 if censored

    @property
    def supported(self):
        return self.observed[:, None] & (self.coverage >= evidence.MIN_SEEN)

    @property
    def contact(self):
        return self.event < 20

    def check(self, n):
        for name, shape in (
            ("timeline", (n, 7, 20, 2, evidence.FEATURES)),
            ("scores", (n, 7, len(evidence.SUMMARY))),
            ("endpoints", (n, 7, 3)),
            ("coverage", (n, 7)),
            ("truth", (n, 7, 3)),
            ("observed", (n,)),
            ("event", (n, 7)),
        ):
            v = getattr(self, name)
            dtype = {"observed": np.bool_, "event": np.uint8}.get(name, np.float32)
            if v.shape != shape or v.dtype != dtype or not np.isfinite(v).all():
                raise ValueError("screening cache dimensions")
        if (
            self.event.max() > 20
            or np.any((self.coverage < 0) | (self.coverage > 1))
            or np.any(self.coverage[~self.observed])
            or np.abs(self.timeline).max() > 10
            or np.abs(self.scores).max() > 10
            or np.abs(self.endpoints).max() > 20
            or np.abs(self.truth).max() > 20
        ):
            raise ValueError("screening cache range")
        return self


def observe(planner, batch, part):
    n = len(batch["plans"])
    xs = [one(planner, batch, part, i) for i in range(n)]
    inputs = {
        f.name: np.stack([getattr(x, f.name) for x in xs])
        for f in fields(evidence.Inputs)
    }
    touch = batch["touch"]
    first = np.where(touch.any(-1), touch.argmax(-1), 20).astype("u1")
    return Data(**inputs, truth=batch["path"][:, :, -1].copy(), event=first).check(n)


def sources():
    base = Path(__file__).resolve().parents[2]
    modules = {
        "experiments/contact_study": "evidence.py dataset.py",
        "experiments/terrain_forecast": "observer.py native.py preview.py tracks.py predict.py sensor.py linear.py dataset.py",
        "experiments/rover_dynamics": "snapshot.py placeholder.json predict.py motion.py response.py features.py observations.py",
        "tools/stereo_preview": "binding.cpp sampling.hpp projection.hpp CMakeLists.txt",
    }
    return {
        f"{directory}/{name}": digest((base / directory / name).read_bytes())
        for directory, names in modules.items()
        for name in names.split()
    }


def design(info, signature, part, planner):
    if info["split"] != origin(part):
        raise ValueError("wrong source partition")
    backend = (
        "NumPy" if planner.backend is observer.NumPy else type(planner.backend).__name__
    )
    return dict(
        version="swept-contact-1",
        part=part,
        source=signature,
        seed=info["seed"],
        groups=info["groups"],
        chunk=info["chunk"],
        motion=planner.motion.identity,
        ranker=planner.wheel.identity,
        backend=backend,
        files=sources(),
    )


def build(source, destination, part, planner, *, verify=False, progress=None):
    base = origin(part)
    info, entries, signature = corpus.catalog(source, base)
    recipe = design(info, signature, part, planner)
    target = destination / part

    def write(path, value):
        if verify:
            if path.read_bytes() != value:
                raise ValueError("feature replay mismatch " + path.name)
        else:
            seal(path, value)

    write(target / "recipe.json", canonical(recipe))
    storage = []
    start = time.perf_counter()
    for j, entry in enumerate(entries):
        raw = corpus.load(source / base, entry, base)
        a = observe(planner, raw, part)
        buf = io.BytesIO()
        np.savez_compressed(buf, **vars(a))
        blob = buf.getvalue()
        name = entry["name"]
        write(target / name, blob)
        storage.append(dict(name=name, count=entry["count"], sha256=digest(blob)))
        if progress and ((j + 1) % 8 == 0 or j + 1 == len(entries)):
            progress(
                f"{part} {entry['first'] + entry['count']}/{info['groups']} in {time.perf_counter() - start:.2f}s"
            )
    result = canonical(dict(recipe=recipe, files=storage))
    write(target / "manifest.json", result)
    return digest(result)


def inventory(root, part, *, expected=None):
    base = origin(part)
    folder = Path(root) / part
    raw = (folder / "manifest.json").read_bytes()
    contents = parse(raw)
    design = contents["recipe"]
    natural(design["seed"], 0, 2**32 - 1)
    natural(design["groups"], 1, corpus.PARTITIONS[base][0])
    natural(design["chunk"], 1, 128)
    if (
        design["part"] != part
        or design["version"] != "swept-contact-1"
        or design["backend"] not in ("Native", "NumPy")
        or design["files"] != sources()
        or not all(
            re.fullmatch("[0-9a-f]{64}", design[k])
            for k in ("motion", "ranker", "source")
        )
        or canonical(contents) != raw
        or canonical(design) != (folder / "recipe.json").read_bytes()
        or (expected is not None and canonical(design) != canonical(expected))
    ):
        raise ValueError("incompatible contact observations")
    return design, contents["files"], digest(raw)


def identity(recipe):
    """Shared context for paired training, calibration and evaluation."""
    return {
        k: recipe[k]
        for k in ("version", "seed", "motion", "ranker", "backend", "files")
    }


def read(root, part, *, expected=None):
    folder = Path(root) / part
    recipe, files, signature = inventory(root, part, expected=expected)
    count = recipe["groups"]
    arrays = None
    for (start, n, name), entry in zip(corpus.chunks(recipe), files, strict=True):
        if entry["name"] != name or entry["count"] != n:
            raise ValueError("screening cache order")
        blob = (folder / name).read_bytes()
        if digest(blob) != entry["sha256"]:
            raise ValueError("screening feature digest")
        with np.load(io.BytesIO(blob), allow_pickle=False) as z:
            group = Data(**dict(z)).check(n)
        if arrays is None:
            arrays = {
                k: np.empty((count, *v.shape[1:]), v.dtype)
                for k, v in vars(group).items()
            }
        for k, v in vars(group).items():
            arrays[k][start : start + n] = v
    return Data(**arrays).check(count), signature


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "motion", "ranker", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("parts", nargs="+", choices=PARTS)
    p.add_argument("--native", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    planner = evidence.Planner.load(a.motion, a.ranker, native=a.native)
    for part in a.parts:
        print(
            build(
                a.source,
                a.out,
                part,
                planner,
                verify=a.verify,
                progress=lambda s: print(s, flush=True),
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
