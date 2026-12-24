"""Generate an offline rig discrepancy and separate synthetic target observations."""

from __future__ import annotations
import argparse
from dataclasses import replace
from pathlib import Path
import cv2
import numpy as np
from rover_replay.records import parse, canonical, digest
from terrain_forecast import sensor
from visual_motion import scene
import make_visual_fixture as frames


def panel(noise, spec):
    # Numerically surveyed panels in 24 poses, including eight withheld poses.
    orient = sensor._rotation(noise)
    center = sensor.OFFSET + [noise.horizontal_m, 0.0, noise.vertical_m]
    rng = np.random.default_rng(95421)
    c = scene.MOUNT.calibration
    groups = []
    for i in range(24):
        z = 0.83 + (i % 3) * 0.64
        x = (-1 if i % 2 else 1) * 0.40 * z
        y = (-1 if i % 4 < 2 else 1) * 0.20 * z
        xyz = np.array(
            [[x + dx, y + dy, z] for dx in (-0.095, 0.095) for dy in (-0.085, 0.085)]
        )
        uv = xyz[:, :2] / z * c.f_px + [c.cx_px, c.cy_px] + rng.normal(0, 0.024, (4, 2))
        points = xyz @ orient.T + center + rng.normal(0, 0.00035, (4, 3))
        depth = xyz[:, 2] + rng.normal(0, 0.003, (4,))
        witness = dict(
            points_m=points.tolist(), pixels=uv.tolist(), axial_m=depth.tolist()
        )
        groups.append(
            dict(
                sample=f"panel-{i:02d}",
                source_sha256=digest(canonical(witness)),
                split="fit" if i < 16 else "check",
                **witness,
            )
        )
    return dict(
        format="rectified-mount-v1",
        origin="synthetic",
        serial=spec["serial"],
        calibration=spec["calibration"],
        reference="base_link",
        frame="left_optical",
        camera=dict(
            width=c.width, height=c.height, fx=c.f_px, fy=c.f_px, cx=c.cx_px, cy=c.cy_px
        ),
        groups=groups,
    )


def specimen(index, change, *, blocks=50):
    known = frames.scene_case(index, "clean").optical.mount
    if change == "yaw":
        m = replace(known, yaw=known.yaw + 0.080)
    elif change == "raised":
        m = replace(known, vertical_m=known.vertical_m + 0.05)
    elif change == "pitch":
        m = replace(known, pitch=known.pitch + 0.045)
    elif change == "nominal":
        m = known
    else:
        raise ValueError("unsupported synthetic mount")
    data = frames.specimen(index, "clean", "none", blocks=blocks, simulated_mount=m)
    survey = panel(m, parse(data["frames/run.json"]))
    data["mount.json"] = canonical(survey) + b"\n"
    return data


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--change", choices=("nominal", "yaw", "raised", "pitch"), default="yaw"
    )
    p.add_argument("--index", type=int, default=357)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    print(frames.write(a.root, specimen(a.index, a.change), verify=a.verify))


if __name__ == "__main__":
    main()
