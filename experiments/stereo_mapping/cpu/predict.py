"""Twin prediction paths for same-input parity and serial timing."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns, process_time_ns
import cv2 as cv
import numpy as np

from stereo_odometry.motion import invert
from .. import filter, geometry as g, memory, rays, render


def calibration(camera):
    if camera.offset_px != 0:
        raise ValueError("unrectified principal points")
    return np.array(
        [camera.f_px, camera.cx_px, camera.cy_px, camera.f_px * camera.baseline_m],
        np.float32,
    )


def timestamp():
    return perf_counter_ns(), process_time_ns()


def duration(t0, t1):
    return dict(wall_ms=(t1[0] - t0[0]) / 1e6, cpu_ms=(t1[1] - t0[1]) / 1e6)


@dataclass(frozen=True)
class Output:
    step: memory.Prediction
    image: np.ndarray
    scale: np.ndarray
    elapsed: dict


class Reference:
    def __init__(self, model):
        if model.kind != "temporal":
            raise ValueError("temporal filter required")
        self.model = model

    @staticmethod
    def project(camera, source, transform):
        return g.project(camera, source, transform)

    @staticmethod
    def describe(previous, left, depth, pose):
        return rays.describe(previous, left, depth, pose)

    def estimate(self, data):
        return self.model.predict(data)

    def predict(self, history, left):
        camera = history.pair.camera
        start = timestamp()
        pose = g.locate(camera, history.pair.left, left, history.measured)
        t1 = timestamp()
        transform = pose.current_from_previous
        step = memory.Prediction(
            pose,
            self.project(camera, history.fused, transform),
            self.project(camera, history.fused, g.right_from_left(camera) @ transform),
        )
        t2 = timestamp()
        sites = self.describe(history.pair, left, step.right_prior, transform)
        t3 = timestamp()
        result = self.estimate(sites.data)
        image = render.image_like(history.pair.right, sites.indices, result.intensity)
        scale = render.image_like(np.zeros_like(left), sites.indices, result.scale)
        finish = timestamp()
        return Output(
            step,
            image,
            scale,
            dict(
                pose=duration(start, t1),
                project=duration(t1, t2),
                features=duration(t2, t3),
                filter=duration(t3, finish),
                prediction=duration(start, finish),
            ),
        )


class Native(Reference):
    def __init__(self, model, *, accelerated=False):
        import _mapping_cpu

        super().__init__(model)
        if (
            len(rays.INPUT) != 24
            or filter.WIDTH != 32
            or filter.taps("temporal") != [7, 8, 9, 10, 11, 14, 15]
        ):
            raise ValueError("mapping topology changed")
        if accelerated and not _mapping_cpu.accelerate:
            raise ValueError("Accelerate unavailable")
        self.cpu = _mapping_cpu
        self.accelerated = accelerated
        order = ("center", "spread", "w1", "b1", "w2", "b2", "w3", "b3")
        self.params = np.concatenate([model.weights[k].ravel() for k in order])

    def project(self, camera, source, transform):
        if (
            source.d.shape != camera.shape
            or transform.shape != (4, 4)
            or not np.array_equal(transform[3], [0, 0, 0, 1])
            or not np.allclose(
                transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5
            )
            or np.linalg.det(transform[:3, :3]) < 0.9999
        ):
            raise ValueError("invalid depth transport")
        return g.Depth(
            *self.cpu.project(
                source.d,
                source.weight,
                np.ascontiguousarray(transform[:3], np.float32),
                calibration(camera),
            )
        )

    def describe(self, previous, left, depth, pose):
        camera = previous.camera
        if depth.d.shape != camera.shape or left.shape != camera.shape:
            raise ValueError("ray extent")
        # Keep OpenCV's moment filters. The native kernel computes the calibrated
        # sweep, masked 5x5 costs and compact rows in source raster order.
        f = left.astype(np.float32)
        mean = cv.blur(f, (5, 5))
        sd = np.sqrt(np.maximum(0, cv.blur(f * f, (5, 5)) - mean**2))
        mean_d = cv.blur(depth.d, (3, 3)) / np.maximum(
            cv.blur(depth.valid.astype(np.float32), (3, 3)), 1e-5
        )
        spread = np.minimum(np.abs(depth.d - mean_d), 3)
        p = invert(g.right_from_left(camera) @ pose)[:3].astype(np.float32)
        p[:, 2] = [float(value) * camera.f_px for value in p[:, 2]]
        p[:, 3] /= camera.baseline_m
        return rays.Rays(
            *self.cpu.describe(
                left,
                previous.left,
                previous.right,
                depth.d,
                depth.weight,
                mean,
                sd,
                spread,
                p,
                calibration(camera),
            )
        )

    def estimate(self, data):
        return filter.Estimate(*self.cpu.estimate(data, self.params, self.accelerated))
