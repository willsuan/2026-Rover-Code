"""Measure the two earlier frames and the local prior before attaching targets."""

from __future__ import annotations

from dataclasses import replace, asdict
import argparse
from pathlib import Path

import cv2
import numpy as np

from rover_replay.records import digest, canonical
from rover_dynamics.observations import relative
from study_io import blocks, opencv
from visual_motion import scene as S, archive
from visual_motion.reacquire import cache, compete
from . import cases as C, edges as E, reference

LENGTH = S.COUNT


def validate(x, n, held):
    shapes = dict(
        pose=(3,),
        body=(E.BODY,),
        delivered=(),
        anchor=(2,),
        delta=(2, 2),
        statistics=(2, E.WIDTH),
        valid=(2,),
        strong=(2,),
        truth=(3,),
    )
    if held:
        shapes["reference"] = (2, 3)
        shapes["support"] = (2,)
    if set(x) != set(shapes):
        raise ValueError("sparse motion keys")
    for k, s in shapes.items():
        dtype = (
            bool
            if k in ("delivered", "valid", "strong", "support")
            else "i4"
            if k == "anchor"
            else float
        )
        a = x[k]
        if (
            a.shape != (n, LENGTH, *s)
            or a.dtype != np.dtype(dtype)
            or not np.isfinite(a).all()
        ):
            raise ValueError("invalid sparse data " + k)
    a = x["anchor"]
    t = np.arange(1, LENGTH + 1)[None, :, None]
    unknown = a < 0
    valid = x["valid"]
    delivered = x["delivered"]
    if (
        delivered[:, ::2].any()
        or np.any(a < -1)
        or np.any(
            (~unknown)
            & (
                (a % 2 != 0)
                | (t - a < 2)
                | (t - a > E.MAXIMUM)
                | ~delivered[:, :, None]
            )
        )
        or np.any(
            (a[:, :, 1] >= 0)
            & ((a[:, :, 1] != t[:, :, 0] - E.LONG) | (a[:, :, 0] <= a[:, :, 1]))
        )
        or np.any(unknown & valid)
        or np.any(x["strong"] & ~valid)
        or x["statistics"][unknown].any()
        or x["delta"][~valid].any()
        or np.max(abs(x["delta"])) > 2.6
    ):
        raise ValueError("inconsistent stereo availability")
    # A nonzero reference must point to an actual earlier exposure.
    i, j, k = np.where(a > 0)
    if not delivered[i, a[i, j, k] - 1].all():
        raise ValueError("nonexistent keyframe")


def record(example, held):
    case = example.case
    if not held:
        # Never render unobserved odd exposures when not comparing with 10 Hz.
        case = replace(
            case, dropped=tuple(sorted(set(case.dropped) | set(range(1, LENGTH, 2))))
        )
    sensors, trace = S.acquire(case)
    x = (sensors.start_up, sensors.command, sensors.gyro, sensors.frames)
    observed = E.arrays(E.acquire(*x))
    if held:
        baseline, mask = reference.evaluate(*x)
        observed.update(reference=baseline.transpose(1, 0, 2).copy(), support=mask)
        if not np.allclose(
            baseline[:, :, 2], observed["pose"][None, :, 2], atol=1e-6, rtol=0
        ):
            raise ValueError("different instance of the body gyro")
    truth = relative(trace.pose[None, E.BLOCK :: E.BLOCK], trace.pose[None, 0])[0]
    identity = C.screen.identify({k: getattr(trace, k)[None] for k in C.E.LAYOUT}, 0)
    if example.physics and identity != example.physics:
        raise ValueError("different physics after selection")
    common = S.identify([sensors.start_up, sensors.command, sensors.gyro, truth])

    def stamp(frames):
        return S.identify(
            [v for pair in frames if pair is not None for v in (pair.left, pair.right)]
        )

    return dict(
        group=example.group,
        appearance=example.appearance,
        seed=case.seed,
        draw=case.index,
        physics=identity,
        motion=common,
        initial=sensors.frames[0] is not None,
        images=stamp(sensors.frames[::2]),
        full=stamp(sensors.frames) if held else None,
    ), dict(observed, truth=truth)


def store(search, pool, root, name, pilot=False):
    items, key = C.examples(search, pool, name, pilot)
    held = name in C.TEST or name == "ordinary"
    cfg = archive.spec("test", 1, 1, C.PILOTS[0] if pilot else C.SEEDS[0])
    cfg.pop("solvers")
    modules = (
        C,
        E,
        C.ground,
        C.old,
        C.screen,
        compete,
        E.accelerated,
        E.wide,
        E.observer,
    )
    if held:
        modules += (reference, reference.inputs, reference.native, reference.ground)
    cfg.update(
        format="keyframe-capture-1",
        scope="synthetic",
        part=name,
        pilot=pilot,
        held=held,
        groups=len(items),
        chunk=2 if pilot else 16,
        selection=key,
        examples=digest(canonical([asdict(v) for v in items])),
        earlier=cache.identity(),
        reference=reference.profile.PROFILE if held else None,
        driver=digest(Path(__file__).read_bytes()),
        modules={m.__name__: digest(Path(m.__file__).read_bytes()) for m in modules},
    )
    repo = blocks.Archive(root / name, cfg, lambda x, n: validate(x, n, held))
    return repo, items


def publish(search, pool, root, name, pilot=False, verify=False, progress=None):
    repo, items = store(search, pool, root, name, pilot)

    def collect(i):
        row, x = record(items[i], repo.recipe["held"])
        return dict(row, index=i), x

    return repo.publish(collect, verify=verify, progress=progress)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("search", "pool", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("names", nargs="+", choices=C.NAMES)
    for flag in ("pilot", "verify"):
        p.add_argument("--" + flag, action="store_true")
    args = p.parse_args()
    opencv.serial()
    cv2.setRNGSeed(30)
    for name in args.names:

        def report(n, t):
            print(name, n, round(t, 2), flush=True)

        print(
            name,
            publish(
                args.search, args.pool, args.root, name, args.pilot, args.verify, report
            ),
            flush=True,
        )
    opencv.verify()


if __name__ == "__main__":
    main()
