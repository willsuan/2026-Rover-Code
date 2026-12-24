"""Assess wide registration on new low-progress motions and uniform controls."""

from __future__ import annotations

from dataclasses import replace, asdict
from pathlib import Path
import argparse

import cv2
import numpy as np

from rover_dynamics import episodes as E
from rover_replay.records import canonical, digest, seal
from slip_recovery import screen
from visual_motion import scene as S
from . import data, cache, model, wide

SEEDS = (627431, 627443)
PILOTS = (627479, 627491)
VIEWS = ("compound", "bands", "dust", "soft")
METHODS = ("prior", "local", "selected", "wide", "checked")
ANCHOR = 21
RETURN = 30


def select(input_path, part, pilot):
    seed = (PILOTS if pilot else SEEDS)[part]
    cfg, chunks, key = E.inventory(input_path, "compound")
    count, take = (16, 2) if pilot else (4096, 128)
    if (
        cfg["episodes"] != count
        or cfg["seed"] != seed
        or cfg["chunk"] != 64
        or any(
            digest(Path(E.__file__).with_name(name).read_bytes()) != stamp
            for name, stamp in cfg["generator"].items()
        )
    ):
        raise ValueError("different stress population")
    fingerprints = []
    labels = []
    for spec in chunks:
        arrays = E.load_chunk(input_path, spec)
        labels.append(np.stack(screen.labels(arrays)))
        fingerprints.extend(screen.identify(arrays, j) for j in range(spec["count"]))
    if len(set(fingerprints)) != count:
        raise ValueError("duplicate simulation")
    distance, stopped = np.concatenate(labels, axis=1)
    ids = screen.rank(distance, stopped, n=take, seed=seed)
    return (
        seed,
        key,
        {
            group: [
                dict(
                    index=i,
                    physics=fingerprints[i],
                    spin_m=float(distance[i]),
                    stall_s=float(stopped[i]),
                )
                for i in ids[group]
            ]
            for group in screen.SETS
        },
    )


def render(seed, record):
    i = record["index"]
    trace = E.simulate(E.draw(seed, "compound", i))
    if (
        screen.identify({k: getattr(trace, k)[None] for k in E.LAYOUT}, 0)
        != record["physics"]
    ):
        raise ValueError("different sampled mechanism")
    truth = S.relative(
        trace.pose[None, RETURN * 5 : RETURN * 5 + 1], trace.pose[None, ANCHOR * 5]
    )[0, 0, :2]
    expected = None
    for name in VIEWS:
        c = replace(S.draw(seed + 40000, name, i), seed=seed)
        x = data.acquire(c, ANCHOR, RETURN)
        if not np.array_equal(x["truth"], truth):
            raise ValueError("different endpoint translation")
        signature = S.identify([x[k] for k in ("commands", "gyro", "up", "truth")])
        if expected is not None and signature != expected:
            raise ValueError("different appearance motion")
        expected = signature
        yield name, x


def one(x, reader):
    e = cache.observations(x)
    estimates, peak, check = wide.compare(e, reader)
    return dict(
        views=S.identify(x["images"]),
        motion=S.identify([x[k] for k in ("commands", "gyro", "up", "truth")]),
        truth=x["truth"].tolist(),
        estimates={k: v.tolist() for k, v in estimates.items()},
        error={k: float(np.linalg.norm(v - x["truth"])) for k, v in estimates.items()},
        proposal=dict(asdict(peak), delta=peak.delta.tolist()),
        reason=check.reason,
    )


def run(directory, part, weights, out, *, pilot=False, verify=False, progress=None):
    cv2.setNumThreads(1)
    reader = model.Model.load(weights, pilot=pilot)
    seed, key, groups = select(directory / str(part), part, pilot)
    records = []
    for group in screen.SETS:
        for j, z in enumerate(groups[group]):
            trials = {k: one(x, reader) for k, x in render(seed, z)}
            records.append(dict(group=group, draw=z, appearances=trials))
            if progress and ((j + 1) % 8 == 0 or pilot):
                progress(str((part, group, j + 1)))
    rec = dict(
        format="wide-motion-1",
        scope="synthetic",
        pilot=pilot,
        seed=seed,
        part=part,
        source=key,
        selection=reader.key,
        rows=records,
        code=digest(Path(__file__).read_bytes()),
        engine=digest(Path(wide.__file__).read_bytes()),
        screen=digest(Path(screen.__file__).read_bytes()),
        capture=digest(Path(data.__file__).read_bytes()),
        dependencies=cache.identity(),
    )
    blob = canonical(rec) + b"\n"
    if verify:
        if out.read_bytes() != blob:
            raise ValueError("changed stress run")
    else:
        seal(out, blob)
    return digest(blob)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("part", type=int, choices=(0, 1))
    for name in ("weights", "out"):
        p.add_argument(name, type=Path)
    for name in ("verify", "pilot"):
        p.add_argument("--" + name, action="store_true")
    print(run(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
