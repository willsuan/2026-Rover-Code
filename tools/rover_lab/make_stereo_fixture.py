"""A stationary plane, exact baseline and deliberate stereo timing failures."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def plane(seed=823, marker=1, disparity=40, blank=False):
    # 50 px black edge at 1.68 m with the 560 px focal length and 0.15 m target.
    rng = np.random.default_rng(seed)
    tex = rng.integers(-18, 19, (480, 704), dtype=np.int16)
    panel = np.full(tex.shape, 211, np.int16)
    if not blank:
        code = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
        tag = cv.aruco.generateImageMarker(code, marker, 50)
        panel[215:265, 295:345] = 30 + tag.astype(np.int32) * 180 // 255
    # All texture and print are physically on the same simulated plane.
    sheet = panel + tex

    def render(x):
        surface = sheet[:, x : x + 640].astype(np.float32)
        view = cv.GaussianBlur(surface, (3, 3), 0.55) + rng.normal(
            0, 0.6, surface.shape
        )
        return np.clip(view, 0, 255).astype(np.uint8)

    return render(0), render(disparity)


def generate(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    meta = dict(
        format="rectified-stereo-v1",
        origin="synthetic",
        run="plane_shift",
        serial="fixture",
        epoch=2,
        frame="left_optical",
        calibration="plane-v1",
        marker_id=1,
        edge_m=0.15,
        camera=dict(
            width=640,
            height=480,
            f_px=560.0,
            cx_px=319.5,
            cy_px=239.5,
            offset_px=0.0,
            baseline_m=0.12,
            span=64,
        ),
        observations=[],
    )
    for i in range(10):
        t = (1000 + 250 * i) * 1_000_000
        row = dict(
            sample=f"plane_{i}",
            file=f"{i}.npz",
            left_ns=t,
            right_ns=t + 500_000,
            ready_ns=t + 55_000_000,
            clock_bound_ns=500_000,
            epoch=2,
            frame="left_optical",
            calibration="plane-v1",
        )
        if i == 2:
            row["right_ns"] = t + 1_500_001
        elif i == 3:
            row["calibration"] = "retired"
        elif i == 4:
            row["ready_ns"] = t + 199_500_000
        elif i == 8:
            row["epoch"] = 3
        left, right = plane(
            1830 + i,
            marker=2 if i == 5 else 1,
            disparity=30 if i == 6 else 40,
            blank=(i == 7),
        )
        np.savez_compressed(path / row["file"], left=left, right=right)
        meta["observations"].append(row)
    (path / "run.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    generate(p.parse_args().output)
