"""Read-only inspection of a recorded 160x160 rectified RGB and axial depth crop.

No ROS, command publisher or manipulation dependency. This score is a research
output, including when the synthetic threshold is exceeded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from .proposal import propose
from .center import recenter


class OfflineEnsemble:
    def __init__(self, folder: Path):
        self.models = []
        config = json.loads((folder / "models.json").read_text())
        if config["scope"] != "synthetic" or config["format"] != "grip-v1":
            raise ValueError("unexpected bundle")
        self.thresholds = config["thresholds"]
        for name in ("137", "211", "367"):
            raw = (folder / f"grip_{name}.onnx").read_bytes()
            if hashlib.sha256(raw).hexdigest() != config["sha256"][name]:
                raise ValueError("model digest mismatch")
            net = cv.dnn.readNetFromONNX(np.frombuffer(raw, dtype=np.uint8))
            net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
            self.models.append(net)

    def infer(self, patch):
        if patch.dtype != np.uint8 or patch.shape != (4, 96, 80):
            raise ValueError("invalid metric crop")
        x = patch[None].astype(np.float32) / 127.5 - 1.0
        result = []
        for net in self.models:
            net.setInput(x)
            output = net.forward()
            if output.shape != (1, 4) or not np.isfinite(output).all():
                raise ValueError("invalid network output")
            result.append(output[0].copy())
        values = np.array(result)
        members = (
            values[:, 2]
            + 0.35 * values[:, 0]
            + 0.15 * values[:, 1]
            + 0.10 * values[:, 3]
        )
        return float(members[0]), float(members.mean() - 0.35 * members.std())

    def inspect(self, view):
        p = propose(view)
        result = dict(
            scope="shadow_only",
            reason=p.quality,
            pixel=p.pixel,
            observed_surface_xyz_m=p.point_m,
            shaft_unit=p.direction,
        )
        if p.pixel is None:
            result["above_synthetic_cut"] = False
            return result
        correction = recenter(view, p)
        result["cross_section"] = dict(
            status=correction.reason,
            pixel=correction.pixel,
            observed_surface_xyz_m=correction.point_m,
            shift_m=correction.shift_m,
            support=correction.support,
        )
        single, ensemble = self.infer(p.patch)
        joint = ensemble + 18.0 * (p.score - 0.75)
        return dict(
            **result,
            template=p.score,
            single=single,
            ensemble=ensemble,
            joint=joint,
            above_synthetic_cut=bool(joint >= self.thresholds["strict"]["joint"]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("crop", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    with np.load(args.crop, allow_pickle=False) as z:
        if (
            z["mode"].item() != "rectified_axial_m"
            or not z["calibration"].item()
            or z["frame"].item() != "optical"
            or z["pair_skew_ms"].item() not in range(11)
        ):
            raise ValueError("missing calibration, registered pair or optical frame")
        observation = SimpleNamespace(
            rgb=z["rgb"], depth=z["depth"], focal=float(z["focal"].item())
        )
    print(
        json.dumps(
            OfflineEnsemble(args.models).inspect(observation),
            allow_nan=False,
            sort_keys=True,
        )
    )
