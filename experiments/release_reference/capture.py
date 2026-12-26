"""Read synchronized release-depth, optional survey images and optional joints."""

from __future__ import annotations
import argparse
from pathlib import Path
from itertools import combinations
import re

import cv2 as cv
import numpy as np
from grip_depth import pair_review as pair
from optical_release import reader as R
from rover_replay.manip import arm, calibration
from rover_replay.records import canonical, digest, identifier, natural
from table_witness import capture as C, measure as M

from . import observer as A, bridge as B

SCHEMA = "receiving-reference-pair-v1"


def hash_value(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("invalid evidence digest")
    return value


def sample(header, spec):
    pair.fields(
        header,
        "schema source run_id epoch capture_sha256 layout_sha256 plate_id witness_id frames arm",
    )
    if (
        header["schema"] != SCHEMA
        or header["source"] != spec["source"]
        or header["run_id"] != spec["run_id"]
        or natural(header["epoch"], 1) != spec["epoch"]
    ):
        raise ValueError("reference recording mismatch")
    stamps = [(eye[-1]["ms"], eye[-1]["error_ms"]) for eye in spec["frames"]]
    frames = header["frames"]
    if frames is None:
        if any(
            header[k] is not None for k in ("layout_sha256", "plate_id", "witness_id")
        ):
            raise ValueError("survey metadata without images")
    else:
        if (
            type(frames) is not list
            or len(frames) != 2
            or header["layout_sha256"] != M.LAYOUT
            or identifier(header["plate_id"]) == identifier(header["witness_id"])
        ):
            raise ValueError("unbound marker layout")
        for c, x in zip(spec["cameras"], frames, strict=True):
            pair.fields(x, "sensor_id calibration_id image_ms error_ms sha256")
            if (
                c["sensor_id"] != x["sensor_id"]
                or c["calibration_id"] != x["calibration_id"]
            ):
                raise ValueError("different auxiliary calibration")
            hash_value(x["sha256"])
            stamps.append((natural(x["image_ms"]), natural(x["error_ms"], 0, 2)))
    q = None
    reading = header["arm"]
    if reading is not None:
        pair.fields(
            reading,
            "ms error_ms epoch seq provenance referenced names q_rad sigma_rad survey_sha256",
        )
        hash_value(reading["survey_sha256"])
        natural(reading["seq"], 1)
        sigma = np.array(reading["sigma_rad"])
        angles = np.array(reading["q_rad"])
        if (
            natural(reading["epoch"], 1) != spec["epoch"]
            or reading["provenance"] != "measured"
            or reading["names"] != list(arm.NAMES)
            or type(reading["referenced"]) is not list
            or len(reading["referenced"]) != 5
            or not all(v is True for v in reading["referenced"])
            or any(
                x.shape != (5,) or x.dtype.kind not in "iuf" or not np.isfinite(x).all()
                for x in (sigma, angles)
            )
            or any(
                type(v) not in (int, float)
                for v in (*reading["sigma_rad"], *reading["q_rad"])
            )
            or np.any((sigma <= 0) | (sigma > 0.005))
        ):
            raise ValueError("invalid independent joint evidence")
        if spec["source"] == "synthetic" and reading["survey_sha256"] != B.SURVEY:
            raise ValueError("unknown arm survey")
        stamps.append((natural(reading["ms"]), natural(reading["error_ms"], 0, 2)))
        q = angles.astype(float).tolist()
    if any(
        t < e or t > spec["now_ms"] or spec["now_ms"] - t + e > 80 for t, e in stamps
    ) or any(abs(t - u) + e + f > 8 for (t, e), (u, f) in combinations(stamps, 2)):
        raise ValueError("unsynchronized references")
    return q


def load(folder):
    key, spec, z = R.load(folder)
    header, receipt = C.load_metadata(folder / "references.json")
    q = sample(header, spec)
    if header["capture_sha256"] != key:
        raise ValueError("reference and depth identities differ")
    images = None
    if header["frames"] is not None:
        images = [
            C.read_image(folder / f"eye{i}.gray", v["sha256"])
            for i, v in enumerate(header["frames"])
        ]
        if np.array_equal(images[0], images[1]):
            raise ValueError("duplicate auxiliary images")
    return key, spec, z, header, receipt, images, q


def inspect(folder, goal, *, without_joints=False, survey=None):
    key, spec, z, header, receipt, images, q = load(folder)
    synthetic = spec["source"] == "synthetic"
    profile = A.Profile.issued() if synthetic else None
    if without_joints:
        q = None
    # A recorded survey can support a geometric diagnostic only. Synthetic
    # localization margins and approvals are unavailable for these records.
    recorded_check = None
    if survey is not None:
        if synthetic or q is None or survey.stat().st_size > 2000000:
            raise ValueError("expected measured joints and an independent local survey")
        data = survey.read_bytes()
        if digest(data) != header["arm"]["survey_sha256"]:
            raise ValueError("wrong measured joint survey")
        fitted = calibration.calibrate(data)
        recorded_check = dict(
            source_sha256=fitted.source_sha256,
            heldout_p95_m=fitted.heldout_p95_m,
            diagnostic=B.check(spec["cameras"], z, fitted.arm, q),
        )
    review = A.Review(spec["cameras"], z, spec["jaw"], images, q, goal, profile)
    return dict(
        format="receiving-reference-review-v1",
        source=spec["source"],
        scope="offline-diagnostic",
        approval=False,
        capture_sha256=key,
        references_sha256=receipt,
        optical=R.PROFILE if profile else None,
        table=A.TABLE_PROFILE if profile else None,
        synthetic_arm=B.SURVEY if profile and q is not None else None,
        recorded_arm=recorded_check,
        marker_mm=review.goal.tolist(),
        review=review.result(detailed=True),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--marker-mm", type=float, nargs=2, required=True, metavar=("X", "Y")
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--without-joints", action="store_true")
    g.add_argument(
        "--survey", type=Path, help="optional separate survey CSV for recorded joints"
    )
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    doc = inspect(
        a.capture, a.marker_mm, without_joints=a.without_joints, survey=a.survey
    )
    print(
        R.save(a.output, canonical(doc) + b"\n", a.verify),
        doc["review"]["methods"]["independent"],
    )


if __name__ == "__main__":
    main()
