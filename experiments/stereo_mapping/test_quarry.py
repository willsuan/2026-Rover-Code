"""Analytic rays and export fixtures. No recording or renderer installation."""

import json

import cv2 as cv
import numpy as np
import pytest

from . import boulders, demo, quarry
from .test_geometry import CAMERA, plane


class LevelGround:
    def elevation(self, x, z):
        return np.zeros_like(x)


def test_heightfield_plane_and_sky():
    camera_to_world = np.eye(4)
    camera_to_world[1, 3] = -1
    d, x, z = quarry.intersections(LevelGround(), CAMERA, camera_to_world)
    assert np.all(d[:57] == 0)
    j, i = np.mgrid[64:110, 0:160]
    np.testing.assert_allclose(d[j, i], (j - 56) * 0.2, atol=1e-5)
    np.testing.assert_allclose(z[j, i], 120 / (j - 56), atol=1e-4)
    np.testing.assert_allclose(x[j, i], (i - 80) / (j - 56), atol=1e-4)
    camera_to_world[1, 0] = 0.1
    with pytest.raises(ValueError, match="level camera"):
        quarry.intersections(LevelGround(), CAMERA, camera_to_world)


def cube():
    normals = np.vstack((np.eye(3), -np.eye(3)))
    return boulders.Rock(
        np.array([0, 0, 3], np.float32),
        np.column_stack((normals, np.ones(6))).astype(np.float32),
        2.0,
        np.array([100, 60, 30], np.float32),
    )


def test_block_intersection_is_shared_and_nearest():
    left = np.eye(4)
    right = left.copy()
    right[0, 3] = CAMERA.baseline_m
    points = []
    for pose, col in ((left, 80), (right, 68)):
        d, x, z = np.zeros((3,) + CAMERA.shape, np.float32)
        d[57, col] = 22
        color = np.zeros(CAMERA.shape + (3,), np.float32)
        hit = boulders.overlay(CAMERA, pose, [cube()], d, x, z, color)
        assert hit[56, col] and not hit[57, col]
        assert d[56, col] == 12 and d[57, col] == 22
        points.append([x[56, col], z[56, col]])
    np.testing.assert_allclose(points, [[0, 2], [0, 2]], atol=1e-6)
    surface = np.zeros((7, 7), np.float32)
    grid = np.arange(7, dtype=np.float32)
    boulders.occluder(cube(), grid - 3, grid[:, None], surface)
    assert np.all(surface[2:5, 2:5] == 1)
    assert surface.sum() == 9


def test_procedural_export_separates_reference_and_reconstruction(tmp_path):
    output = tmp_path / "clip"

    def source():
        for i in range(2):
            pair = plane(i * 3)
            rgb = np.repeat(pair.left[:, :, None], 3, axis=2)
            depth = np.full(CAMERA.shape, 12, np.float32)
            ref = quarry.Reference(np.eye(4), rgb, depth, depth)
            yield i, i * 200_000, pair, ref

    threads = cv.getNumThreads()
    try:
        demo.export(source(), output, {"kind": "procedural"})
    finally:
        cv.setNumThreads(threads)
    info = json.loads((output / "scene.json").read_text())
    assert (output / "cloud.bin").stat().st_size == info["count"] * 11 * 4
    assert (output / "cloud.rgb").stat().st_size == info["count"] * 3
    a, b = info["frames"]
    assert a["pred"] is None and b["pred"] and b["scale"] is None
    assert b["T_world_left"] != b["T_world_left_reference"]
    d = cv.imread(str(output / b["disparity"]), cv.IMREAD_UNCHANGED)
    assert d.dtype == np.uint16 and np.all(d == 12 * info["fixed_point_scale"])
