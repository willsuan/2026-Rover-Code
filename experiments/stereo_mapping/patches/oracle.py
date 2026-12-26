"""Measure the sparse reference itself on the procedural demonstration."""

from argparse import ArgumentParser
from pathlib import Path

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_quality.data import Images
from study_io.opencv import serial
from .. import quarry, synthetic
from . import match


def check(scene):
    raw = (scene / "scene.json").read_bytes()
    manifest = parse(raw)
    if (
        manifest["kind"] != "procedural"
        or manifest["seed"] != quarry.DEMO
        or len(manifest["frames"]) != synthetic.COUNT
        or manifest["fixed_point_scale"] != 256
    ):
        raise ValueError("original 84-frame demonstration required")
    checks = serial()
    groups, entries = [], []
    for i, row in enumerate(manifest["frames"]):
        if row["index"] != i:
            raise ValueError("misordered frame")

        def read(name, dtype=np.uint8):
            leaf = Path(row[name])
            if leaf.name != row[name] or leaf.suffix != ".png":
                raise ValueError("unexpected frame path")
            image = cv.imread(str(scene / leaf), cv.IMREAD_UNCHANGED)
            if (
                image is None
                or image.dtype != dtype
                or image.shape != quarry.CAMERA.shape
            ):
                raise ValueError("invalid fixture image")
            return image

        pair = Images(quarry.CAMERA, read("left"), read("right"))
        labels = match.reciprocal(pair)
        truth = read("right_disparity", np.uint16).astype(np.float32) / 256
        groups.append(
            np.column_stack(
                (
                    labels.disparity,
                    truth.ravel()[labels.indices],
                    labels.strict,
                )
            )
        )
        entries.append(
            [i, labels.corners, len(labels.indices), int(labels.strict.sum())]
        )
    patch, reference, strict = np.concatenate(groups).T

    def describe(select):
        finite = select & (reference > 0)
        error = np.abs(patch[finite] - reference[finite])
        return dict(
            accepted=int(select.sum()),
            finite=int(finite.sum()),
            mae=float(error.mean(dtype=float)),
            p95=float(np.percentile(error, 95)),
            above_one=int((error > 1).sum()),
            axial_above_ten_percent=int((error > patch[finite] * 0.1).sum()),
        )

    return dict(
        opencv=checks,
        scene=digest(raw),
        matcher=digest(Path(match.__file__).read_bytes()),
        frames=entries,
        corners=sum(row[1] for row in entries),
        main=describe(np.ones(len(strict), bool)),
        strict=describe(strict > 0),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = check(args.scene)
    seal(args.output, canonical(report))
    print(report["corners"], report["main"], report["strict"])


if __name__ == "__main__":
    main()
