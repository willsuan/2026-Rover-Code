"""One measured contour per call. No physical device or simulation required."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from hazard_map import analytic, predict
from rover_replay.records import canonical, digest, parse
from single_survey import export as converter, project, recheck, runtime as survey
from terrain_forecast import preview

from . import measure, select


METHODS = ("single", "tuned", "depth", "agreement")
MODES = ("reference", "raw", "checked")


@dataclass(frozen=True)
class Output:
    raised: np.ndarray
    measured: np.ndarray
    reason: str
    risk: np.ndarray | None = None
    rechecked: bool = False


class Graph:
    def __init__(self, m, blob):
        self.model = m
        self.net = cv2.dnn.readNetFromONNX(np.frombuffer(blob, dtype="u1"))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def forward(self, x, observed):
        values = np.ascontiguousarray(x[None].astype("f2", copy=False), dtype="f4")
        self.net.setInput(values, "evidence")
        logits = self.net.forward("surface")
        return predict.decode(logits, observed, self.model.net.threshold)


def load_graphs(folder, selection, models, pilot):
    raw = (folder / "graphs.json").read_bytes()
    doc = parse(raw)
    if (
        raw != canonical(doc) + b"\n"
        or doc["format"] != "stereo-height-onnx-1"
        or doc["scope"] != "synthetic"
        or doc["selection"] != selection
        or doc["pilot"] is not pilot
        or set(doc["graphs"]) != set(models)
        or doc["generator"] != digest(Path(converter.__file__).read_bytes())
    ):
        raise ValueError("stereo graph manifest")
    graphs = {}
    for arm, m in models.items():
        blob = (folder / (arm + ".onnx")).read_bytes()
        if doc["graphs"][arm] != dict(model=m.net.identity, graph=digest(blob)):
            raise ValueError("changed stereo graph")
        graphs[arm] = Graph(m, blob)
    return graphs, digest(raw)


class Pipeline:
    """Construct per worker. OpenCV DNN retains the previous tensor."""

    def __init__(self, folder, compiled=None, pilot=False):
        doc, self.models, self.key = select.load(folder, pilot)
        self.selected = doc["selected"]
        self.rule = doc["geometry"]["rule"]
        self.graphs = {}
        self.native = self.graph_id = None
        if compiled is not None:
            self.native = survey.Native()
            self.graphs, self.graph_id = load_graphs(
                compiled, self.key, self.models, pilot
            )

    def _neural(self, arm, pair, p, native):
        grid = p.preview
        ready = grid.plane is not None and not grid.reason
        observed = np.array([ready])
        x = p.channels
        if arm != "depth":
            y = (
                measure.appearance(pair, grid.plane)
                if ready and arm == "agreement"
                else np.zeros((len(measure.COSTS), *x.shape[1:]), "f4")
            )
            x = measure.inputs(x, y, arm)
        if native:
            return self.graphs[arm].forward(x, observed)
        return self.models[arm].net.batch(x[None], observed)

    def run(self, arm, pair, mode="reference"):
        if mode not in MODES or arm not in ("single", "tuned", *measure.ARMS):
            raise ValueError("stereo inference mode")
        fast = mode != "reference"
        if fast and self.native is None:
            raise ValueError("no compiled stereo implementation")
        image = measure.disparity(pair)
        risk = None
        if arm == "single":
            grid = (
                self.native.patch(image, False).preview
                if fast
                else preview.preview(image)
            )
            raised = analytic.original(grid.field[None])[0]
        else:
            p = (
                self.native.patch(image, arm != "tuned")
                if fast
                else project.patch(image)
            )
            grid = p.preview
            if arm == "tuned":
                raised = analytic.apply(p.channels[None].astype("f2"), self.rule)[0][0]
            else:
                a = self._neural(arm, pair, p, fast)
                raised, risk = a.raised[0], a.risk[0]
                if mode == "checked" and recheck.borderline(
                    risk, self.models[arm].net.threshold
                ):
                    return replace(self.run(arm, pair), rechecked=True)
        return Output(raised, grid.field[1] >= 0.30, grid.reason, risk)
