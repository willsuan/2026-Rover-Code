"""Coarse detection, original-pixel stereo, one immutable disparity per key."""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2 as cv
import numpy as np

from ..window import capture, fast, native, stream


@dataclass(frozen=True)
class Scale:
    ratio: float = 0.625
    budget: int = 750
    accurate: bool = False
    interpolate: bool = False
    rescue: bool = True

    def __post_init__(self):
        if (
            type(self.ratio) is not float
            or not 0.375 <= self.ratio <= 1.0
            or type(self.budget) is not int
            or not 100 <= self.budget <= capture.BUDGET
            or any(
                type(v) is not bool
                for v in (self.accurate, self.interpolate, self.rescue)
            )
        ):
            raise ValueError("descriptor configuration")


class Extract:
    def __init__(self, options):
        self.options = options
        self.budget = None
        self.detector = None

    def extract(self, view, budget):
        if self.budget != budget:
            self.detector = cv.SIFT_create(
                nfeatures=budget,
                nOctaveLayers=3,
                contrastThreshold=0.014,
                edgeThreshold=12,
                enable_precise_upscale=self.options.accurate,
            )
            self.budget = budget
        height, width = view.left.shape
        ratio = self.options.ratio
        shape = round(width * ratio), round(height * ratio)
        raw = (
            view.left
            if shape == (width, height)
            else cv.resize(view.left, shape, interpolation=cv.INTER_AREA)
        )
        keys, d = self.detector.detectAndCompute(raw, None)
        points = np.array([k.pt for k in keys], np.float32).reshape(-1, 2)
        if len(points):
            d = np.sqrt(d / np.maximum(1.0, d.sum(axis=1, keepdims=True)))
            if shape != (width, height):
                # OpenCV samples pixel centers. Use actual rounded dimensions
                # on each axis, without modifying the camera calibration.
                factor = np.asarray((width / shape[0], height / shape[1]), np.float32)
                points = (points + 0.5) * factor - 0.5
        return points, d


class Frame(fast.Frame):
    """Reuse both rejected and accepted correlations within one view."""

    def __init__(self, view, extractor, budget):
        super().__init__(view, extractor, budget)
        self.interpolate = extractor.options.interpolate

    def _measure(self, index):
        import _stereo_patch as backend

        camera = self.view.camera
        return backend.disparities(
            self.view.left,
            self.view.right,
            np.ascontiguousarray(self.p[index], float),
            min(128, camera.span),
            camera.offset_px,
            self.interpolate,
        )

    def disparity(self, index, cache=True):
        if not cache:
            return self._measure(index)
        needed = index[~self.ready[index]]
        self.queries += len(index)
        self.hits += len(index) - len(needed)
        if len(needed):
            self.values[needed] = self._measure(needed)
            self.ready[needed] = True
        return self.values[index]


class Pair:
    def __init__(self, options):
        self.extractor = Extract(options)
        self.previous = None

    def match(self, a, b, budget):
        current = self.previous
        if current is None or current.view is not a or current.budget != budget:
            current = Frame(a, self.extractor, budget)
        following = Frame(b, self.extractor, budget)
        result = fast.join(current, following)
        self.previous = following
        return result


def depth_count(matches):
    return int(np.isfinite(matches.next_disparity).sum())


class Observer:
    """Try full-size detection on a thin match. Never merge two extractions."""

    def __init__(self, options=Scale()):
        self.options = options
        self.coarse = Pair(options)
        self.large = Pair(
            replace(options, ratio=1.0, budget=capture.BUDGET, rescue=False)
        )
        self.attempts = 0
        self.substitutions = 0

    def __call__(self, a, b, *, budget=capture.BUDGET):
        if (
            a.camera != b.camera
            or type(budget) is not int
            or not 100 <= budget <= capture.BUDGET
        ):
            raise ValueError("descriptor input")
        reduced = self.coarse.match(a, b, min(budget, self.options.budget))
        n = depth_count(reduced)
        if self.options.rescue and (len(reduced) < 36 or n < 20):
            self.attempts += 1
            full = self.large.match(a, b, budget)
            if (depth_count(full), len(full)) > (n, len(reduced)):
                self.substitutions += 1
                return full
        else:
            self.large.previous = None
        return reduced


class Reader(stream.Reader):
    """The existing time, pose, depth and reset checks remain authoritative."""

    def __init__(self, camera, *, usable_rows=None, options=Scale()):
        self.options = options
        self.attempts = 0
        self.substitutions = 0
        super().__init__(
            camera,
            usable_rows=usable_rows,
            solver=native.solve,
            matcher=lambda: Observer(options),
        )

    def update(self, *args, **kwargs):
        detector = self._detector
        a, b = detector.attempts, detector.substitutions
        value = super().update(*args, **kwargs)
        self.attempts += detector.attempts - a
        self.substitutions += detector.substitutions - b
        return value
