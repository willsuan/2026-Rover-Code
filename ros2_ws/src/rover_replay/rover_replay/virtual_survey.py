"""Synthetic static panels for exercising the grouped extrinsics fitter."""

from __future__ import annotations

from dataclasses import asdict
import numpy as np

from perception.post_observation import Camera

from .mount import PoseFit
from .records import canonical, digest, identifier, natural


def generate(
    camera: Camera, pose: PoseFit, *, serial: str, calibration: str, seed: int
):
    """Return camera, optical-axis depth and metric readings with independent noise.

    Panels are generated at multiple ranges in every quadrant. The synthetic
    reference frame is base_link. A group digest identifies the readings.
    """
    rng = np.random.default_rng(natural(seed, 0, 2**32 - 1))
    groups = []
    for i in range(24):
        z = (1.0 + 0.69 * (i % 3)) + rng.uniform(-0.06, 0.06)
        uv = np.array(
            [
                camera.width * (0.19 if i % 2 else 0.81),
                camera.height * (0.28 if i % 4 < 2 else 0.72),
            ]
        )
        center = np.linalg.solve(camera.matrix(), np.r_[uv, 1.0]) * z
        pts = center + np.array(
            [[dx, dy, 0.0] for dx in (-0.087, 0.0, 0.087) for dy in (-0.087, 0.087)]
        )
        pix = pts @ camera.matrix().T
        surveyed = pts @ pose.rotation.T + pose.position
        readings = dict(
            points_m=(surveyed + rng.normal(0, 0.00025, pts.shape)).tolist(),
            pixels=(
                pix[:, :2] / pix[:, 2:] + rng.normal(0, 0.15, (len(pts), 2))
            ).tolist(),
            axial_m=(pts[:, 2] + rng.normal(0, 0.004, len(pts))).tolist(),
        )
        groups.append(
            dict(
                sample=f"panel-{i}",
                source_sha256=digest(canonical(readings)),
                split="fit" if i < 16 else "check",
                **readings,
            )
        )
    return canonical(
        dict(
            format="rectified-mount-v1",
            origin="synthetic",
            serial=identifier(serial),
            calibration=identifier(calibration),
            reference="base_link",
            frame="left_optical",
            camera=asdict(camera),
            groups=groups,
        )
    )
