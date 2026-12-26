"""Calibrate a fixed rectangular-worktop survey from empty-fixture measurements."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from optical_release import instrument as I
from optical_release.reader import save
from rover_replay.records import canonical, digest
from static_witness import field, source as G

from . import support as P, source as X


def observed(cameras, depth):
    return dict(
        format="outer-depth-survey-v1",
        scope="synthetic",
        approval=False,
        pose=cameras,
        samples_sha256=G.fingerprint(depth),
        references=P.calibrate(cameras, depth),
    )


def audit(survey, checks):
    # This evaluator can read dimensions. The issued survey has no true shape.
    geometry = field.geometry_audit()
    if geometry["max_yaw_rad"] < X.F.LARGE or any(
        eye["minimum_margin_mm"] <= 0 for eye in geometry["eyes"]
    ):
        raise ValueError("central crop can see the changed support outline")
    center = geometry["table_center_base_mm"] - 1000 * I.ORIGIN[:2]
    half = geometry["half_width_mm"]
    errors = {}
    for key, spec in survey["references"].items():
        sides = []
        for axis, record in enumerate(spec["sides"]):
            expected = center @ P.NORMALS[axis] + half[axis // 2]
            limit = record["limit_mm"]
            sides.append(None if limit is None else float(limit - expected))
        errors[key] = sides
    return dict(
        format="outer-depth-audit-v1",
        scope="synthetic",
        approval=False,
        sources=G.code(X, P, field, X.rays),
        central_geometry_sha256=digest(canonical(geometry) + b"\n"),
        signed_limit_errors_mm=errors,
        ray_counts=checks,
        survey=digest(canonical(survey) + b"\n"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("survey", type=Path)
    p.add_argument("audit", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    cameras, depth, checks = X.calibration()
    survey = observed(cameras, depth)
    validation = audit(survey, checks)
    print(save(a.survey, canonical(survey) + b"\n", a.verify))
    print(save(a.audit, canonical(validation) + b"\n", a.verify))
    for key, ref in survey["references"].items():
        print(key, ref["retained_per_eye"], validation["signed_limit_errors_mm"][key])
    print("max ray error m", np.max([x["max_m"] for x in checks]))


if __name__ == "__main__":
    main()
