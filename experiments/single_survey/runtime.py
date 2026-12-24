"""Explicit native and OpenCV paths for the synthetic survey, one frame per call."""

from __future__ import annotations
from pathlib import Path

import cv2
import numpy as np

from hazard_map import features, predict, analytic
from rover_replay.records import canonical, digest, parse
from terrain_forecast import preview, sensor
from . import project, select


class Native:
    def __init__(self):
        import _survey_native

        k = sensor.RIG.camera
        expected = np.array(
            [[0, -0.5, np.sqrt(0.75)], [-1, 0, 0], [0, -np.sqrt(0.75), -0.5]]
        )
        if (
            (k.width, k.height, k.fx, k.fy, k.cx, k.cy)
            != (384, 240, 218, 218, 191.5, 119.5)
            or (sensor.STRIDE, sensor.BASELINE, sensor.MULTIPLIER) != (2, 0.12, 16)
            or not np.array_equal(sensor.OFFSET, [0.08, 0, 0.344])
            or not np.allclose(sensor.RIG.rotation(), expected, rtol=0, atol=1e-14)
            or (preview.ROWS, preview.COLS, preview.RES, preview.X_MIN)
            != (48, 52, 0.05, 0.5)
            or not np.isclose(preview.Y_MIN, -1.2, rtol=0, atol=1e-14)
            or project.LAYERS != (0.041, 0.082)
        ):
            raise ValueError("different survey camera")
        self.camera = _survey_native.Projector()

    def patch(self, image, rays=True):
        values, *p = self.camera.project(image, rays)
        return features.Patch(values, preview.Preview(*p))


class Graph:
    """Use one instance per worker. OpenCV stores the last input on the net."""

    def __init__(self, net, blob):
        self.arm = net.meta["arm"]
        self.cut = net.threshold
        self.engine = cv2.dnn.readNetFromONNX(np.frombuffer(blob, dtype="u1"))
        self.engine.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.engine.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def raw(self, patch):
        x = project.ablate(patch.channels, self.arm)
        if (
            x.dtype not in (np.float16, np.float32)
            or not np.isfinite(x).all()
            or np.max(abs(x)) > 5
        ):
            raise ValueError("bad graph inputs")
        t = np.ascontiguousarray(x[None].astype("f2", copy=False), dtype="f4")
        self.engine.setInput(t, "evidence")
        return self.engine.forward("surface")

    def predict(self, patch):
        support = patch.preview.plane is not None and not patch.preview.reason
        m = predict.decode(self.raw(patch), np.array([support]), self.cut)
        return predict.Maps(m.risk[0], m.height[0], m.raised[0])


def graphs(folder, models, selection, pilot):
    note = (folder / "graphs.json").read_bytes()
    info = parse(note)
    if (
        canonical(info) + b"\n" != note
        or info["format"] != "one-depth-onnx-1"
        or info["scope"] != "synthetic"
        or info["selection"] != selection
        or info["pilot"] is not pilot
        or set(info["artifacts"]) != set(models)
        or info["generator"]
        != digest(Path(__file__).with_name("export.py").read_bytes())
    ):
        raise ValueError("wrong survey graph bundle")
    result = {}
    for arm, net in models.items():
        blob = (folder / (arm + ".onnx")).read_bytes()
        if info["artifacts"][arm] != dict(
            model=net.identity, graph=digest(blob), threshold=net.threshold
        ):
            raise ValueError("changed terrain graph")
        result[arm] = Graph(net, blob)
    return result, digest(note)


class Methods:
    def __init__(self, folder, onnx, pilot=False):
        selection, self.models, self.key = select.load(folder, pilot)
        self.rule = selection["geometry"]["rule"]
        self.chosen = selection["selected"]
        self.compiled, self.graph_id = graphs(onnx, self.models, self.key, pilot)
        self.native = Native()
        self.methods = {}
        for arm in ("single", "tuned", *self.models):
            self.methods[arm] = lambda image, k=arm: self.apply(k, image, False)
            self.methods[arm + "_native"] = lambda image, k=arm: self.apply(
                k, image, True
            )
            if arm in self.models:
                self.methods[arm + "_opencv"] = lambda image, k=arm: self.apply(
                    k, image, True, compiled=True
                )

    def apply(self, arm, image, native, compiled=False):
        if arm == "single":
            grid = (
                self.native.patch(image, False).preview
                if native
                else preview.preview(image)
            )
            return analytic.original(grid.field[None])[0], grid.field[1] >= 0.30
        p = (
            self.native.patch(image, arm in ("local", "rays"))
            if native
            else project.patch(image)
        )
        if arm == "tuned":
            raised = analytic.apply(p.channels[None].astype("f2"), self.rule)[0][0]
        else:
            engine = self.compiled if compiled else self.models
            raised = engine[arm].predict(p).raised
        return raised, p.preview.field[1] >= 0.30
