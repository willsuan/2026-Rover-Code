"""Compare a receiving registration with measured static depth from before pickup."""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2 as cv
from grasp_revisit import recording
from grip_depth.pair_review import fields
from optical_release.reader import save
from rover_replay.records import canonical, digest, parse
from servo_witness import reader as S
from table_witness.measure import Change
from . import evidence as E, rank as R

FORMAT = "static-depth-pair-v1"
ISSUED = "a53ccb0e3c62d418611b2ca7a8861c39a9c1854cfc7b1050286b1d10eea0f8a3"


def load_model(path, pilot):
    raw = path.read_bytes()
    document = parse(raw)
    if (
        document["scope"] != "synthetic"
        or document["approval"] is not False
        or document["pilot"] is not pilot
        or document["format"] != "static-depth-registration-v1"
        or document["features"] != list(E.NAMES)
        or set(document["models"]) != set(R.BASELINES)
        or not pilot
        and digest(raw) != ISSUED
    ):
        raise ValueError("unknown static model")
    for model in document["models"].values():
        R.weights(model["weights"])
        if not R.MIN_MARGIN <= model["margin"] <= 1:
            raise ValueError("invalid model margin")
    return document["models"], digest(raw)


def proposal(reference):
    """Extract only an independently admitted candidate transform."""
    history = reference["methods"]["history"]
    if history["reason"] != "accepted":
        return None
    frame = reference["original"]["frames"][history["frame"]]
    return Change(**frame["change"])


def observe(reference, before, after, models):
    proposed = proposal(reference)
    evidence = None
    if proposed is not None:
        if proposed.distance() <= E.IGNORE_MM:
            evidence = dict(
                reason="small_correction", correction_mm=proposed.distance()
            )
        else:
            evidence = E.describe(before, after, proposed)
    return dict(
        reference=reference,
        evidence=evidence,
        **R.decide(reference["methods"], evidence, models),
    )


def compare(previous, window, reference, models, before=None):
    """Skip cloud construction for prior holds and negligible corrections."""
    proposed = proposal(reference)
    if proposed is None or proposed.distance() <= E.IGNORE_MM:
        return observe(reference, None, None, models)
    if previous is not None and before is None:
        before = E.clouds(*previous, 9)
    current = E.clouds(*window.inputs[:2], 5)
    return observe(reference, before, current, models)


def bind(before, capture, tracking):
    return dict(
        format=FORMAT,
        source="synthetic",
        before_sha256=before,
        capture_sha256=capture,
        tracking_sha256=tracking,
    )


def metadata(path):
    if path.stat().st_size > 100_000:
        raise ValueError("excessive metadata")
    raw = path.read_bytes()
    return digest(raw), parse(raw)


def load(before, after, goal):
    capture, tracking, window, feedback = S.load(after, goal)
    received, post = metadata(after / "capture.json")
    if received != capture:
        raise ValueError("changed receiving capture")
    stamped, binding = metadata(after / "static.json")
    fields(binding, "format source before_sha256 capture_sha256 tracking_sha256")
    prior = None
    old = None
    if before is not None:
        prior, spec = metadata(before / "capture.json")
        if (
            spec["source"] != "synthetic"
            or spec["run_id"] != post["run_id"]
            or spec["epoch"] != post["epoch"]
            or spec["now_ms"]
            >= min(v[0]["ms"] - v[0]["error_ms"] for v in post["frames"])
        ):
            raise ValueError("unmatched source observation")
        for a, b in zip(spec["cameras"], post["cameras"], strict=True):
            # The receiving reader gives the reported calibration a content ID.
            # Require every intrinsic, extrinsic and sensor ID to match exactly.
            if dict(a, calibration_id=b["calibration_id"]) != b:
                raise ValueError("unmatched reference camera")
        arrays = recording.paired.read_arrays(
            before / "frames.npz", spec["sha256"], extended=True
        )
        recording.prepare(spec, *arrays)
        old = spec["cameras"], arrays[1]
    if binding != bind(prior, capture, tracking):
        raise ValueError("unbound source observation")
    return stamped, old, window, feedback


def review(before, after, goal, model, pilot=False):
    models, receipt = load_model(model, pilot)
    pair, previous, window, feedback = load(before, after, goal)
    reference = window.evaluate(feedback)
    return dict(
        format="static-depth-review-v1",
        scope="synthetic",
        approval=False,
        pilot=pilot,
        observation_sha256=pair,
        model_sha256=receipt,
        marker_mm=window.marker.tolist(),
        result=compare(previous, window, reference, models),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--before", type=Path)
    p.add_argument(
        "--marker-mm", nargs=2, type=float, required=True, metavar=("X", "Y")
    )
    p.add_argument("--model", type=Path, default=Path(__file__).with_name("model.json"))
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    verdict = review(a.before, a.capture, a.marker_mm, a.model, a.pilot)
    print(save(a.output, canonical(verdict) + b"\n", a.verify))
    print(verdict["result"]["gates"])


if __name__ == "__main__":
    main()
