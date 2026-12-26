"""Review a synchronized synthetic release and its separately recorded request."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv
import numpy as np

from grip_depth.pair_review import fields
from optical_release import reader as R
from release_reference import observer as A
from rover_replay.records import canonical, natural
from table_witness import capture as files
from witness_layout import reader as W, observer as H

from . import tracking as J

FORMAT = "receiving-held-servo-v1"


def images(folder, spec, receipt, header):
    fields(
        header,
        "format source run_id epoch capture_sha256 layout_sha256 survey_sha256 frames feedback",
    )
    centers, layout = W.identity("relocated")
    if (
        spec["source"] != "synthetic"
        or header["source"] != spec["source"]
        or header["format"] != FORMAT
        or header["run_id"] != spec["run_id"]
        or natural(header["epoch"], 1) != spec["epoch"]
        or header["capture_sha256"] != receipt
        or header["layout_sha256"] != layout
        or header["survey_sha256"] != A.B.SURVEY
        or type(header["frames"]) is not list
        or len(header["frames"]) != 2
    ):
        raise ValueError("unbound held-servo record")
    gray = []
    for i, (camera, frame, depth) in enumerate(
        zip(spec["cameras"], header["frames"], spec["frames"], strict=True)
    ):
        fields(frame, "sensor_id calibration_id image_ms error_ms sha256")
        if (
            frame["sensor_id"] != camera["sensor_id"]
            or frame["calibration_id"] != camera["calibration_id"]
            or natural(frame["image_ms"]) != depth[-1]["ms"]
            or natural(frame["error_ms"], 0, 2) != depth[-1]["error_ms"]
        ):
            raise ValueError("unbound servo reference image")
        gray.append(files.read_image(folder / f"eye{i}.gray", frame["sha256"]))
    if np.array_equal(*gray):
        raise ValueError("duplicate reference image")
    return centers, gray


def timing(spec):
    return dict(
        epoch=spec["epoch"],
        frames=[
            [dict(ms=q["ms"], error_ms=q["error_ms"]) for q in v]
            for v in spec["frames"]
        ],
        now_ms=spec["now_ms"],
    )


class Window:
    """One optical input, with optional repeat queries under different telemetry."""

    def __init__(self, cameras, z, slides, gray, marker, profile, centers, clock):
        self.inputs = (cameras, z, slides, gray)
        self.marker = A.D.marker(marker)
        self.profile = profile
        self.centers = centers
        self.clock = clock
        self.cache = {}

    def original(self, q):
        reader = H.Review(
            *self.inputs, q, self.marker, self.profile, centers=self.centers
        )
        baseline = reader.decide("independent")
        return dict(
            decision=baseline,
            frames=reader.frames,
            jaw=reader.jaw,
            witness=reader.marks[1].reason,
        )

    def evaluate(self, feedback):
        q, diagnostics = J.check(feedback, self.clock, self.profile.arm)
        original = None
        if q is not None:
            token = tuple(q)
            if token not in self.cache:
                self.cache[token] = self.original(q)
            original = self.cache[token]
        verdicts = J.apply(original["decision"] if original else None, diagnostics)
        return dict(
            feedback=feedback,
            diagnostics=diagnostics,
            original=original,
            methods=verdicts,
        )


def load(folder, marker):
    receipt, spec, z = R.load(folder)
    header, reference = files.load_metadata(folder / "tracking.json")
    centers, gray = images(folder, spec, receipt, header)
    reader = Window(
        spec["cameras"],
        z,
        spec["jaw"],
        gray,
        marker,
        A.Profile.issued(),
        centers,
        timing(spec),
    )
    return receipt, reference, reader, header["feedback"]


def review(folder, marker):
    receipt, reference, reader, feedback = load(folder, marker)
    result = reader.evaluate(feedback)
    return dict(
        format="receiving-held-servo-diagnostic-v1",
        scope="synthetic",
        approval=False,
        capture_sha256=receipt,
        tracking_sha256=reference,
        marker_mm=reader.marker.tolist(),
        result=result,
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
    value = review(a.capture, a.marker_mm)
    print(
        R.save(a.output, canonical(value) + b"\n", a.verify),
        value["result"]["methods"]["history"],
    )


if __name__ == "__main__":
    main()
