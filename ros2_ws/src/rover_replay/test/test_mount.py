"""The survey fixture is numeric. No camera or depth sensor is acquired."""

import numpy as np
import pytest
from rover_replay.mount import solve
from rover_replay.records import canonical, digest


def example():
    rng = np.random.default_rng(57403)
    rotation = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    origin = np.array([0.28, 0.06, 0.87])
    groups = []
    for i in range(24):
        z = 1.1 + (i % 3) * 0.74
        x = (-1 if i % 2 else 1) * 0.245 * z
        y = (-1 if i % 4 < 2 else 1) * 0.157 * z
        pts = np.array(
            [[x + dx, y + dy, z] for dx in (-0.09, 0.09) for dy in (-0.09, 0.09)]
        )
        pixels = (
            pts[:, :2] / z * 552.0
            + np.array([319.5, 199.5])
            + rng.normal(0, 0.15, (4, 2))
        )
        if i == 2:
            pixels[:, 0] += 23.0
        groups.append(
            dict(
                sample=f"g{i}",
                split="fit" if i < 16 else "check",
                source_sha256=digest(str(i).encode()),
                points_m=(
                    pts @ rotation.T + origin + rng.normal(0, 0.0002, (4, 3))
                ).tolist(),
                pixels=pixels.tolist(),
                axial_m=(pts[:, 2] + rng.normal(0, 0.004, 4)).tolist(),
            )
        )
    return dict(
        format="rectified-mount-v1",
        origin="synthetic",
        serial="fixture",
        calibration="demo",
        reference="base_link",
        frame="left_optical",
        camera=dict(width=640, height=400, fx=552.0, fy=552.0, cx=319.5, cy=199.5),
        groups=groups,
    )


def test_recovers_extrinsics_excluding_whole_misregistered_panel():
    r = solve(canonical(example()))
    assert r["reviewable"] and not r["hardware_authorized"]
    assert r["excluded"] == ["g2"]
    assert (
        np.linalg.norm(
            np.array(r["reference_from_optical"])[:3, 3] - [0.28, 0.06, 0.87]
        )
        < 0.003
    )
    assert r["check"]["point_error_m"]["p95"] < 0.020
    assert np.linalg.eigvalsh(r["sensitivity"]["covariance"]).min() > -1.0e-12


def test_heldout_depth_and_pixels_cannot_change_fit():
    d = example()
    first = solve(canonical(d))
    for row in d["groups"][16:]:
        row["axial_m"] = [z + 0.10 for z in row["axial_m"]]
        row["pixels"][1][0] += 10
    second = solve(canonical(d))
    assert first["reference_from_optical"] == second["reference_from_optical"]
    assert not second["reviewable"] and {"pixel_error", "depth_error"} <= set(
        second["holds"]
    )
    for row in d["groups"][16:]:
        row["axial_m"] = [None] * 4
    assert "depth_coverage" in solve(canonical(d))["holds"]


@pytest.mark.parametrize("case", ["reuse", "duplicate", "planar", "wrong_frame"])
def test_invalid_groups(case):
    d = example()
    if case == "reuse":
        d["groups"][-1]["points_m"] = list(reversed(d["groups"][0]["points_m"]))
    elif case == "duplicate":
        d["groups"][-1]["source_sha256"] = d["groups"][0]["source_sha256"]
    elif case == "planar":
        for row in d["groups"]:
            for pt in row["points_m"]:
                pt[0] = 2.0
    else:
        d["frame"] = "right"
    with pytest.raises(ValueError):
        solve(canonical(d))
