"""Per-extraction bearing correction for the existing offline stereo reader."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..devon import CAMERA
from ..exposure_transfer import reader
from ..trails import scale
from ..window import capture, fast, native, stream


@dataclass(frozen=True)
class Centres:
    # Units are detector-input pixels. The sign convention is measured minus true.
    horizontal: float = 0.0
    vertical: float = 0.0
    sample: bool = False
    precise: bool = False

    def __post_init__(self):
        if (
            any(
                type(v) is not float or not -0.5 <= v <= 0.5
                for v in (self.horizontal, self.vertical)
            )
            or type(self.sample) is not bool
            or type(self.precise) is not bool
            or (self.precise and (self.sample or self.horizontal or self.vertical))
        ):
            raise ValueError("invalid detector convention")

    def offset(self, ratio):
        size = np.array([CAMERA.width, CAMERA.height], float)
        return size / np.rint(size * ratio) * [self.horizontal, self.vertical]


TRIALS = {
    "stock": Centres(),
    "rays": Centres(0.25, 0.25),
    "patch": Centres(0.25, 0.25, sample=True),
    "precise": Centres(precise=True),
    "horizontal": Centres(0.25, 0.0),
    "vertical": Centres(0.0, 0.25),
    "opposite": Centres(-0.25, -0.25),
    "half": Centres(0.125, 0.125),
    "extra": Centres(0.375, 0.375),
}


def corrected(tracks, offset):
    """Move optical coordinates only. Never change a matched disparity here."""
    return replace(
        tracks, left=tracks.left - offset, next_left=tracks.next_left - offset
    )


class SampleFrame(scale.Frame):
    """Change only stereo sampling, keeping descriptor selection and ties fixed."""

    def __init__(self, view, extractor, budget, offset):
        super().__init__(view, extractor, budget)
        self.offset = offset

    def _measure(self, index):
        import _stereo_patch

        points = np.ascontiguousarray(self.p[index], float) - self.offset
        camera = self.view.camera
        return _stereo_patch.disparities(
            self.view.left,
            self.view.right,
            points,
            min(128, camera.span),
            camera.offset_px,
            self.interpolate,
        )


class SamplePair(scale.Pair):
    def __init__(self, options, convention):
        super().__init__(options)
        self.offset = convention.offset(options.ratio)

    def match(self, a, b, budget):
        current = self.previous
        if current is None or current.view is not a or current.budget != budget:
            current = SampleFrame(a, self.extractor, budget, self.offset)
        following = SampleFrame(b, self.extractor, budget, self.offset)
        result = fast.join(current, following)
        self.previous = following
        return result


class Detector(scale.Observer):
    """Correct only after the unmodified coarse/full retry decision."""

    def __init__(self, convention):
        super().__init__(scale.Scale(accurate=convention.precise))
        self.convention = convention
        if convention.sample:
            self.coarse = SamplePair(self.coarse.extractor.options, convention)
            self.large = SamplePair(self.large.extractor.options, convention)
        self.original = None

    def __call__(self, a, b, *, budget=capture.BUDGET):
        before = self.substitutions
        self.original = super().__call__(a, b, budget=budget)
        if not (self.convention.horizontal or self.convention.vertical):
            return self.original
        # Full-resolution retries have a different offset in the final image.
        ratio = 1.0 if self.substitutions > before else self.options.ratio
        return corrected(self.original, self.convention.offset(ratio))


class Motion(stream.Reader):
    def __init__(self, convention):
        self.attempts = self.substitutions = 0
        self.original = None
        super().__init__(
            CAMERA, solver=native.solve, matcher=lambda: Detector(convention)
        )

    def update(self, *args, **kwargs):
        detector = self._detector
        a, b = detector.attempts, detector.substitutions
        result = super().update(*args, **kwargs)
        self.attempts += detector.attempts - a
        self.substitutions += detector.substitutions - b
        self.original = detector.original if result.pair is not None else None
        return result


class Reader(reader.Reader):
    """Identical exposure policy, timestamps, tracking, solver and reset logic."""

    def __init__(self, convention):
        if type(convention) is not Centres:
            raise ValueError("missing detector convention")
        super().__init__("adaptive")
        self.trails = Motion(convention)
