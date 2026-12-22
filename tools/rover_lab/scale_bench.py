"""Compare scale-card detectors on controlled, rectified inert images.

Target placement, angle, brightness, blur and clutter vary. The negative
cohorts expose missing, incorrect and duplicate IDs. Only the scorer sees the
requested marker count and projected side length.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, seal
from rover_replay.site.fixture import landscape
from rover_replay.site.quality import VIEWS
from perception.post_observation import Rejected, _refined
from perception.scale_card import card_width

KINDS = ("single", "absent", "wrong", "duplicate", "conflict")


def frame(seed, kind):
    rng = np.random.default_rng(seed)
    role = VIEWS[seed % len(VIEWS)]
    gray = cv.cvtColor(landscape(seed, role, "scale"), cv.COLOR_BGR2GRAY)
    w = int(rng.integers(27, 78))
    d = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    for j in range(
        {"absent": 0, "single": 1, "wrong": 1, "duplicate": 2, "conflict": 2}[kind]
    ):
        marker = 17 if kind == "wrong" or (j and kind == "conflict") else 31
        card = cv.aruco.generateImageMarker(d, marker, 120)
        # An 18% white border on each side.
        card = cv.copyMakeBorder(card, 22, 22, 22, 22, cv.BORDER_CONSTANT, value=255)
        x = int(rng.integers(84, 155)) + 240 * j
        y = int(rng.integers(84, 203))
        rot = cv.getRotationMatrix2D(
            (81.5, 81.5), float(rng.uniform(-180, 180)), w / 120.0
        )
        rot[:, 2] += [x - 81.5, y - 81.5]
        cv.warpAffine(
            card,
            rot,
            (gray.shape[1], gray.shape[0]),
            dst=gray,
            borderMode=cv.BORDER_TRANSPARENT,
        )
    blur = float(rng.uniform(0.25, 1.05))
    gray = cv.GaussianBlur(gray, (7, 7), blur)
    image = np.clip(
        gray * rng.uniform(0.55, 0.94) + rng.normal(14, 2.5, gray.shape), 0, 255
    ).astype(np.uint8)
    return image, w


def candidates(mode):
    d = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    p = cv.aruco.DetectorParameters()
    if mode == "narrow":
        p.adaptiveThreshWinSizeMax = 3

    detector = cv.aruco.ArucoDetector(d, p)

    def detect(gray):
        if mode == "separate":
            try:
                return card_width(gray, 31)
            except Rejected:
                return None
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is None or ids.size != 1 or int(ids.item()) != 31:
            return None
        c = corners[0].reshape(4, 2)
        if mode != "default":
            try:
                c = _refined(gray, c)[0]
            except Rejected:
                return None
        sides = np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)
        if sides.min() < 22 or sides.max() > 1.16 * sides.min():
            return None
        return float(np.mean(sides))

    return detect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv.setNumThreads(1)
    modes = {k: candidates(k) for k in ("default", "narrow", "separate")}
    rows = []
    for k, kind in enumerate(KINDS):
        for i in range(args.trials):
            seed = args.seed + k * args.trials + i
            gray, width = frame(seed, kind)
            values = {}
            for name in np.random.default_rng(seed).permutation(list(modes)):
                t = time.perf_counter_ns()
                pred = modes[name](gray)
                values[str(name)] = dict(
                    prediction=pred, elapsed_us=(time.perf_counter_ns() - t) / 1e3
                )
            rows.append(
                dict(
                    seed=seed,
                    kind=kind,
                    side=width if kind == "single" else None,
                    values=values,
                )
            )
    scores = {}
    for name in modes:
        error = [
            abs(row["side"] / row["values"][name]["prediction"] - 1) * 100
            for row in rows
            if row["side"] and row["values"][name]["prediction"]
        ]
        scores[name] = dict(
            accepted={
                k: sum(
                    row["values"][name]["prediction"] is not None
                    for row in rows
                    if row["kind"] == k
                )
                for k in KINDS
            },
            scale_error_p95_percent=float(np.percentile(error, 95)) if error else None,
            latency_p95_us=float(
                np.percentile([r["values"][name]["elapsed_us"] for r in rows], 95)
            ),
        )
    summary = dict(
        scope="synthetic-inert-scale",
        opencv=cv.__version__,
        trials_each=args.trials,
        first_seed=args.seed,
        scores=scores,
    )
    print(canonical(summary).decode())
    seal(args.output, canonical(dict(**summary, rows=rows)) + b"\n")


if __name__ == "__main__":
    main()
