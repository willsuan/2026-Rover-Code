"""Collect controls and common short/long evidence separately from new estimation."""

from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import argparse
import cv2

from keyframe_motion import capture as earlier, cohort, profile
from rover_replay.records import canonical, digest
from study_io import blocks, opencv
from visual_motion import archive
from . import panels


def store(pool, root, name, pilot):
    samples, source = panels.held(pool, name, pilot)
    cfg = archive.spec("test", 1, 1, (panels.PILOT if pilot else panels.SEEDS)[-1])
    cfg.pop("solvers")
    ref = earlier.reference
    e = earlier.E
    cfg.update(
        format="precision-controls-1",
        part=name,
        pilot=pilot,
        groups=len(samples),
        chunk=2 if pilot else 16,
        selection=source,
        examples=digest(canonical([asdict(x) for x in samples])),
        measurements=earlier.cache.identity(),
        targeted=ref.profile.PROFILE,
        keyframes=profile.PROFILE,
        driver=digest(Path(__file__).read_bytes()),
        modules=cohort.software(
            panels,
            panels.screen,
            earlier.compete,
            e.accelerated,
            e.wide,
            e.observer,
            ref,
            ref.inputs,
            ref.native,
            ref.ground,
            profile,
        ),
    )
    repo = blocks.Archive(root / name, cfg, lambda x, n: earlier.validate(x, n, True))
    return repo, samples


def publish(pool, root, name, pilot=False, verify=False, progress=None):
    repo, samples = store(pool, root, name, pilot)

    def collect(i):
        record, x = earlier.record(samples[i], True)
        return dict(record, index=i), x

    return repo.publish(collect, verify=verify, progress=progress)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pool", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("names", nargs="+", choices=panels.TEST)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    opencv.serial()
    cv2.setRNGSeed(30)
    for name in args.names:

        def status(n, t):
            print(name, n, round(t, 2), flush=True)

        print(
            name,
            publish(args.pool, args.root, name, args.pilot, args.verify, status),
            flush=True,
        )
    opencv.verify()


if __name__ == "__main__":
    main()
