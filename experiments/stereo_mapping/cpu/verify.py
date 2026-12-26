"""Exercise both native backends without recordings or a trained model."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import cv2 as cv
import numpy as np

from stereo_quality.data import Images, Stereo
from stereo_odometry.devon import CAMERA
from study_io.opencv import serial

from .. import filter, geometry as g, quarry, rays
from . import predict


def fixture(rng):
    values = {
        key: rng.normal(0, 0.18, size=shape).astype(np.float32)
        for key, shape in filter.shapes("temporal").items()
    }
    values["spread"].fill(20)
    return filter.Model("temporal", values)


def parity(reference, native, pair, left, depth, transform):
    a = reference.project(pair.camera, depth, transform)
    b = native.project(pair.camera, depth, transform)
    np.testing.assert_array_equal(a.d, b.d)
    np.testing.assert_array_equal(a.weight, b.weight)
    old = reference.describe(pair, left, a, transform)
    new = native.describe(pair, left, b, transform)
    np.testing.assert_array_equal(old.indices, new.indices)
    np.testing.assert_allclose(old.data, new.data, rtol=0, atol=1e-4)
    u = reference.estimate(old.data)
    v = native.estimate(new.data)
    np.testing.assert_allclose(u.intensity, v.intensity, rtol=0, atol=1e-3)
    np.testing.assert_allclose(u.scale, v.scale, rtol=0, atol=1e-3)


def invalid(native):
    params = native.params
    x = np.ones((5, len(rays.INPUT)), np.float32)
    damaged = x.copy()
    damaged[0, 0] = np.nan
    for data, p in (
        (damaged, params),
        (x.astype(float), params),
        (x[:, :-1].copy(), params),
        (x, params[:-1]),
        (x, np.zeros_like(params)),
    ):
        try:
            native.cpu.estimate(data, p, native.accelerated)
        except (TypeError, ValueError):
            continue
        raise AssertionError("invalid input accepted")
    d = np.ones((80, 128), np.float32)
    t = np.eye(4, dtype=np.float32)[:3]
    c = np.array([120, 64, 40, 24], np.float32)
    for depth, support, pose, intrinsics in (
        (d, d[:-1], t, c),
        (d, d, t[:2], c),
        (d, d, t, c[:-1]),
        (d, np.zeros_like(d), t, c),
        (d, d, t, -c),
    ):
        try:
            native.cpu.project(depth, support, pose, intrinsics)
        except (TypeError, ValueError):
            continue
        raise AssertionError("invalid projection accepted")


def check(model=None):
    serial()
    rng = np.random.default_rng(771)
    temporal = fixture(rng) if model is None else filter.load(model)[0]["temporal"]
    reference = predict.Reference(temporal)
    portable = predict.Native(temporal)
    paths = [portable]
    if portable.cpu.accelerate:
        paths.append(predict.Native(temporal, accelerated=True))
    for path in paths:
        invalid(path)
    small = Stereo(160, 112, 120.0, 80.0, 56.0, 0.0, 0.2, 32)
    count = 0
    for camera in (small, CAMERA, quarry.CAMERA):
        images = rng.integers(0, 256, (3,) + camera.shape, dtype=np.uint8)
        previous = Images(camera, images[0], images[1])
        for i in range(4):
            transform = np.eye(4)
            d = rng.uniform(0.75, 94, camera.shape).astype(np.float32)
            w = rng.uniform(0.05, 2, camera.shape).astype(np.float32)
            if i == 0:
                d[:] = 8.015625  # interpolation ties and replicated boundaries
            elif i == 1:
                d[::3] = w[::3] = 0
                transform[2, 3] = -0.8
            elif i == 2:
                transform[:3, :3] = cv.Rodrigues(rng.normal(size=3) * 0.1)[0]
                transform[:3, 3] = rng.normal(size=3) * 0.15
            else:
                d.fill(0)
                w.fill(0)
            for path in paths:
                parity(reference, path, previous, images[2], g.Depth(d, w), transform)
                count += 1
    return count


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    print(check(p.parse_args().model), "native comparisons passed")


if __name__ == "__main__":
    main()
