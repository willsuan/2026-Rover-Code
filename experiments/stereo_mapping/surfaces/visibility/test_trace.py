"""Analytic planes, visibility changes and native input boundaries."""

import numpy as np
import pytest

from . import TRACE

vis = pytest.importorskip("_ray_visibility")


def scene(d=12.0, prediction=12.0):
    camera = np.array([50, 20, 16, 12.5], np.float32)
    poses = np.tile(np.eye(4, dtype=np.float32)[:3], (6, 1, 1))
    depth = np.full((6, 32, 40), d, np.float32)
    weight = np.ones_like(depth)
    ids = np.array([16 * 40 + 20], np.int32)
    estimate = np.array([prediction], np.float32)
    return [poses, camera, depth, weight, ids, estimate]


def read(params):
    data = vis.trace(*params)
    assert data.shape == (1, len(TRACE)) and np.isfinite(data).all()
    return dict(zip(TRACE, data[0], strict=True))


def test_supported_unobserved_and_blocked():
    full = read(scene())
    assert full["support"] == 1 and full["blocked"] == 0
    assert full["minimum"] == 6 and full["average"] == 6
    assert full["unknown"] == full["step"] == 0
    data = scene()
    data[2][:] = 0
    data[3][:] = 0
    missing = read(data)
    assert missing["available"] == missing["support"] == missing["step"] == 0
    assert missing["unknown"] == 1 and missing["blocked"] == 0
    behind = read(scene(d=24))
    assert behind["hidden"] == behind["blocked"] == 1
    assert behind["minimum"] == 0 and behind["crossings"] == 6
    clear = read(scene(d=8))
    assert clear["clear"] == 1 and clear["support"] == clear["hidden"] == 0


def test_update_on_measured_plane_requires_stable_observations():
    data = scene(prediction=11.8)
    assert read(data)["step"] == pytest.approx(0.2, abs=0.01)
    data[2][2:] = 0
    data[3][2:] = 0
    assert read(data)["step"] == 0
    data = scene(prediction=12.2)
    assert read(data)["step"] == pytest.approx(-0.2, abs=0.01)
    data[2][:, :, 21] = 30
    assert read(data)["step"] == 0


def test_perpendicular_motion_uses_spatial_derivative():
    data = scene(prediction=11.8)
    data[0][:, 0, 3] = 0.0625
    # Source coordinate is u=20+0.25*q and the plane d=12+0.6*(u-23).
    # Therefore source disparity minus q has slope -0.85 and root q=12.
    data[2][:] = np.maximum(1, 12 + 0.6 * (np.arange(40) - 23))
    row = read(data)
    assert row["sensitivity"] == pytest.approx(0.85, abs=0.0001)
    assert row["step"] == pytest.approx(0.2, abs=0.01)
    data[0][:, 0, 3] = 12
    outside = read(data)
    assert outside["inside"] == outside["support"] == outside["step"] == 0


@pytest.mark.parametrize(
    "fault",
    [
        "reflected",
        "improper",
        "empty",
        "missing",
        "depth",
        "mass",
        "calibration",
        "order",
        "invalid",
    ],
)
def test_invalid_scans(fault):
    data = scene()
    if fault == "reflected":
        data[0][0, 0, 0] = -1
    if fault == "improper":
        data[0][0, 1, 0] = 0.01
    if fault == "empty":
        data[0] = data[0][:0]
    if fault == "missing":
        data[2] = data[2][:1]
    if fault == "depth":
        data[2][0, 0, 0] = float("nan")
    if fault == "mass":
        data[3][0, 0, 0] = 0
    if fault == "calibration":
        data[1][0] = 0
    if fault == "order":
        data[4] = np.array([50, 50], np.int32)
        data[5] = np.array([12, 12], np.float32)
    if fault == "invalid":
        data[5][0] = float("inf")
    with pytest.raises(ValueError):
        vis.trace(*data)


def test_explicit_empty_set_and_index_dtype():
    data = scene()
    data[4] = data[4][:0]
    data[5] = data[5][:0]
    assert vis.trace(*data).shape == (0, len(TRACE))
    data[4] = data[4].astype(np.int64)
    with pytest.raises(TypeError):
        vis.trace(*data)


def test_open_path_can_disagree_with_a_supported_endpoint():
    params = scene()
    params[0][:, 0, 3] = 0.10
    usual = read(params)
    # At q=12 the endpoint projects to u=24.8 in every translated view.
    # Halfway to it the camera ray projects at u=29.6 behind a nearer stripe.
    params[2][:, :, 30] = 26
    obstructed = read(params)
    for key in TRACE[:-6]:
        assert usual[key] == obstructed[key]
    assert usual["support"] == obstructed["support"] == 1
    assert usual["blocked"] == 0 and obstructed["blocked"] == 1
    assert obstructed["unknown"] > usual["unknown"]


def test_profiles_match_native_samples_under_viewpoint_changes():
    from . import profiles

    rng = np.random.default_rng(24)
    params = scene()
    params[0][:, :, 3] = rng.uniform(-0.12, 0.12, (6, 3))
    params[2][:] = rng.uniform(2, 32, params[2].shape)
    params[3][:] = rng.uniform(0.2, 1, params[3].shape)
    params[3][params[2] < 5] = 0
    params[2][params[3] == 0] = 0
    params[4] = np.sort(rng.choice(40 * 32, 80, replace=False)).astype(np.int32)
    params[5] = rng.uniform(5, 40, 80).astype(np.float32)
    expected = vis.trace(*params)
    for index, pixel in enumerate(params[4]):
        values, states, points = profiles.probe(*params[:4], pixel, params[5][index])
        np.testing.assert_allclose(values, expected[index, -6:], atol=1e-6, rtol=1e-5)
        assert states.shape == (6, 6) and np.all(states < 4)
        np.testing.assert_allclose(
            points[:, 2],
            np.asarray(profiles.FRACTIONS) * 12.5 / params[5][index],
            rtol=5e-6,
        )
