"""Re-evaluate a synthetic paired placement from depth, images and encoder evidence."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from optical_release import reader as R
from release_reference import capture as C
from rover_replay.records import canonical, digest, natural

from . import trial as T, observer as H

FORMAT = "receiving-witness-layout-v1"


def identity(name):
    layouts, key = T.layouts()
    if name not in layouts:
        raise ValueError("unknown survey name")
    centers = layouts[name]
    raw = canonical(
        dict(geometry=key, layout=name, ids=list(C.M.WITNESS), centers=centers)
    )
    return centers, digest(raw)


def sample(header, spec, receipt):
    C.pair.fields(
        header,
        "format source run_id epoch capture_sha256 layout layout_sha256 frames arm",
    )
    centers, layout = identity(header["layout"])
    if (
        header["format"] != FORMAT
        or header["source"] != "synthetic"
        or header["source"] != spec["source"]
        or receipt != header["capture_sha256"]
        or header["layout_sha256"] != layout
        or type(header["frames"]) is not list
        or len(header["frames"]) != 2
    ):
        raise ValueError("unbound synthetic witness layout")
    # The original reference parser knows the joint contract. Invoke its
    # joint-only path, so it cannot assume a different base-marker survey.
    q = C.sample(
        dict(
            schema=C.SCHEMA,
            source=header["source"],
            run_id=header["run_id"],
            epoch=header["epoch"],
            capture_sha256=receipt,
            arm=header["arm"],
            frames=None,
            plate_id=None,
            witness_id=None,
            layout_sha256=None,
        ),
        spec,
    )
    if q is None:
        raise ValueError("joint sample required")
    # Synthetic final exposures have exactly the same timing as final depths.
    # The bound above therefore covers every time pair, including both images.
    for camera, depth, row in zip(
        spec["cameras"], spec["frames"], header["frames"], strict=True
    ):
        C.pair.fields(row, "sensor_id calibration_id image_ms error_ms sha256")
        C.hash_value(row["sha256"])
        if (
            row["sensor_id"] != camera["sensor_id"]
            or row["calibration_id"] != camera["calibration_id"]
            or natural(row["image_ms"]) != depth[-1]["ms"]
            or natural(row["error_ms"], 0, 2) != depth[-1]["error_ms"]
        ):
            raise ValueError("survey image does not match final exposure")
    return centers, q


def load(folder, goal):
    receipt, spec, z = R.load(folder)
    header, reference = C.C.load_metadata(folder / "witness.json")
    centers, q = sample(header, spec, receipt)
    images = [
        C.C.read_image(folder / f"eye{i}.gray", row["sha256"])
        for i, row in enumerate(header["frames"])
    ]
    if np.array_equal(*images):
        raise ValueError("repeated survey image")
    inputs = (spec["cameras"], z, spec["jaw"], images, q, goal, T.A.Profile.issued())
    return receipt, reference, header["layout"], centers, inputs


def review(folder, goal):
    receipt, reference, name, centers, inputs = load(folder, goal)
    observed = H.Review(*inputs, centers=centers)
    return dict(
        format="receiving-witness-diagnostic-v1",
        source="synthetic",
        scope="offline-diagnostic",
        approval=False,
        layout=name,
        centers_mm=centers,
        capture_sha256=receipt,
        reference_sha256=reference,
        marker_mm=observed.goal.tolist(),
        review=observed.result(detailed=True),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--marker-mm", nargs=2, type=float, required=True, metavar=("X", "Y")
    )
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    result = review(a.capture, a.marker_mm)
    print(
        R.save(a.output, canonical(result) + b"\n", a.verify),
        result["review"]["methods"]["independent"],
    )


if __name__ == "__main__":
    main()
