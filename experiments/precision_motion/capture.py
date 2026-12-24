"""Seal the new camera evidence, checking the source motion and image bytes."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

from ground_motion import plane, native
from keyframe_motion import capture as K, edges as E
from rover_dynamics.observations import relative
from rover_replay.records import canonical, digest
from study_io import blocks, opencv
from visual_motion import scene as S, archive
from . import control, panels as P, observed as O, materials as M

PARTS = (*M.EARLY, *M.ADDED, *P.TEST)
EXTRA = tuple(O.Additional.__annotations__)


def unpack(x):
    for j in range(S.COUNT):
        edges = E.Edges(*(x[k][j] for k in E.Edges.__annotations__))
        yield E.Update(j + 1, x["pose"][j], x["body"][j], x["delivered"][j], edges)


def validate(x, n, standalone):
    if standalone:
        K.validate({k: v for k, v in x.items() if k not in EXTRA}, n, False)
    elif set(x) != set(EXTRA):
        raise ValueError("unrecognized precision fields")
    dims = {
        "plane": (len(O.CONTEXT),),
        "fine": (2, 2),
        "refined": (2,),
        "refinement": (2, len(O.LOCAL)),
    }
    for k, d in dims.items():
        a = x[k]
        if (
            a.shape != (n, S.COUNT, *d)
            or a.dtype != np.dtype(bool if k == "refined" else float)
            or not np.isfinite(a).all()
            or a[:, ::2].any()
        ):
            raise ValueError("invalid precision measurement " + k)
    missing = ~x["refined"]
    h = x["plane"]
    ok = h[:, :, 6]
    if (
        x["fine"][missing].any()
        or x["refinement"][missing].any()
        or np.max(abs(x["fine"])) > 2.6
        or np.max(abs(h[:, :, :3])) > 0.09
        or np.any((ok != 0) & (ok != 1))
        or np.any((ok == 1) & ((h[:, :, 7] < 1) | (h[:, :, 8] > 1.200001)))
        or (standalone and (x["refined"] & ~x["valid"]).any())
    ):
        raise ValueError("unsupported camera evidence")


def record(sample, earlier=None):
    c = sample.case
    c = replace(c, dropped=tuple(sorted(set(c.dropped) | set(range(1, S.COUNT, 2)))))
    sensors, trace = S.acquire(c)
    images = sensors.frames
    if earlier is None:
        obs = E.acquire(sensors.start_up, sensors.command, sensors.gyro, images)
        x = E.arrays(obs)
    else:
        row, coarse = earlier
        obs = unpack(coarse)
        x = {}
    x.update(O.replay(sensors.start_up, images, obs))
    truth = relative(trace.pose[None, E.BLOCK :: E.BLOCK], trace.pose[None, 0])[0]
    source = P.screen.identify(
        {k: getattr(trace, k)[None] for k in P.episodes.LAYOUT}, 0
    )
    if sample.physics and source != sample.physics:
        raise ValueError("different motion from physical selection")
    meta = dict(
        group=sample.group,
        appearance=sample.appearance,
        seed=c.seed,
        draw=c.index,
        physics=source,
        initial=images[0] is not None,
        motion=S.identify([sensors.start_up, sensors.command, sensors.gyro, truth]),
        images=S.identify(
            [a for img in images if img is not None for a in (img.left, img.right)]
        ),
    )
    if earlier is None:
        x["truth"] = truth
    elif (
        any(row[k] != v for k, v in meta.items())
        or not np.array_equal(truth, coarse["truth"])
        or (x["refined"] & ~coarse["valid"]).any()
    ):
        raise ValueError("different clock, pixels or labels from control")
    return meta, x


def modules():
    return {
        m.__name__: digest(Path(m.__file__).read_bytes())
        for m in (
            E,
            K,
            P,
            M,
            P.screen,
            control,
            O,
            O.direct,
            O.alignment,
            O.fast_plane,
            O.spectrum,
            O.features,
            O.metric,
            plane,
            native,
            O.rig,
        )
    }


def store(search, old, pool, controls, root, name, pilot):
    if name not in PARTS or type(pilot) is not bool:
        raise ValueError("unknown precision archive")
    base = None
    if name in M.ADDED:
        items, key = M.supplement(search, name, pilot)
    else:
        if name in M.EARLY:
            base, items = K.store(search, pool, old, name, pilot)
        else:
            base, items = control.store(pool, controls, name, pilot)
        key = base.inventory()[1]
    cfg = archive.spec("test", 1, 1, (P.PILOT if pilot else P.SEEDS)[-1])
    cfg.pop("solvers")
    cfg.update(
        format="precision-observations-1",
        part=name,
        pilot=pilot,
        groups=len(items),
        chunk=2 if pilot else 16,
        examples=digest(canonical([asdict(x) for x in items])),
        source=key,
        standalone=base is None,
        modules=modules(),
        earlier=K.cache.identity(),
        driver=digest(Path(__file__).read_bytes()),
    )
    repo = blocks.Archive(root / name, cfg, lambda x, n: validate(x, n, base is None))
    return repo, items, base


def publish(paths, name, pilot=False, verify=False, progress=None):
    repo, items, base = store(*paths, name, pilot)
    source = {}
    if base is not None:
        source = {r["index"]: (r, x) for r, x in base.read()}
        if len(source) != len(items):
            raise ValueError("different number of controls")

    def collect(i):
        row, x = record(items[i], source.get(i))
        return dict(row, index=i), x

    return repo.publish(collect, verify=verify, progress=progress)


def arguments(p):
    for k in ("search", "old", "pool", "controls", "root"):
        p.add_argument(k, type=Path)
    for flag in ("verify", "pilot"):
        p.add_argument("--" + flag, action="store_true")


def paths(a):
    return a.search, a.old, a.pool, a.controls, a.root


def main():
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("parts", nargs="+", choices=PARTS)
    a = p.parse_args()
    opencv.serial()
    cv2.setRNGSeed(30)
    for name in a.parts:

        def progress(n, t):
            print(name, n, round(t, 2), flush=True)

        print(name, publish(paths(a), name, a.pilot, a.verify, progress), flush=True)
    opencv.verify()


if __name__ == "__main__":
    main()
