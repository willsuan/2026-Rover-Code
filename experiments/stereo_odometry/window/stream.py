"""Incremental stereo review for an arbitrary fixed, rectified camera."""

from __future__ import annotations

from dataclasses import dataclass

from stereo_quality.data import Images, Stereo
from .. import descriptors, pipeline, motion
from . import tracker, capture

WIDTH = 4
RATIO = 0.1
ITERATIONS = 6


def optical_to_body(previous_from_current, mount):
    """Change both ends of the increment. Include the camera lever arm."""
    return mount @ previous_from_current @ motion.invert(mount)


@dataclass(frozen=True)
class Reading:
    reason: str
    tracks: int = 0
    pair: capture.Pair | None = None
    step: tracker.Step | None = None

    @property
    def accepted(self):
        return self.step is not None and self.step.rolling is not None


class Reader:
    """Take one measurement per slot. A gap disconnects both adjacent intervals."""

    def __init__(
        self, camera, *, usable_rows=None, solver=None, matcher=descriptors.Recovery
    ):
        if not isinstance(camera, Stereo):
            raise ValueError("invalid stereo camera")
        self.camera = camera
        self.rows = camera.height if usable_rows is None else usable_rows
        if type(self.rows) is not int or not 48 <= self.rows <= camera.height:
            raise ValueError("invalid stereo mask")
        self._matcher = matcher
        self._options = {} if solver is None else {"solver": solver}
        self._index = -1
        self._last_valid = 0
        self._failed = False
        self._clear()

    def _clear(self):
        self._detector = self._matcher()
        self._tracker = tracker.Tracker(
            self.camera, WIDTH, RATIO, ITERATIONS, **self._options
        )
        self._last = None
        self._stamp = None
        self._bound = None

    def _freeze(self, image):
        if not isinstance(image, Images) or image.camera != self.camera:
            raise ValueError("camera identity changed")

        def copy(a):
            result = a.copy(order="C")
            if self.rows < self.camera.height:
                # Protect descriptors and correlation from fixed chassis pixels.
                result[self.rows :] = result[self.rows - 1]
            result.flags.writeable = False
            return result

        return Images(self.camera, copy(image.left), copy(image.right))

    def _measure(self, i, stamp_ns, bound_ns, current):
        if self._last is None:
            return Reading("initial" if i == 0 else "restart")
        delta = stamp_ns - self._stamp
        error = bound_ns + self._bound
        if delta <= error or delta < 1000 or delta + error > capture.GAP * 1000:
            self._clear()
            return Reading(
                "interval_uncertain"
                if delta <= error or delta < 1000
                else "capture_gap"
            )
        tracks = self._detector(self._last, current, budget=capture.BUDGET)
        if self.rows < self.camera.height:
            # Both 11-pixel patches including their fractional sample must fit.
            bottom = self.rows - 6
            tracks = tracks.subset(
                (tracks.left[:, 1] < bottom) & (tracks.next_left[:, 1] < bottom)
            )
        status = pipeline.evaluate(self.camera, tracks, ("stereo",))["stereo"]
        status.pop("solve_ns")
        pair = capture.Pair(i, delta // 1000, tracks, status)
        step = self._tracker.update(pair)
        return Reading(status.get("reason", ""), len(tracks), pair, step)

    def update(self, index, stamp_ns=None, image=None, *, bound_ns=0, loss=""):
        if self._failed:
            raise ValueError("aborted stereo review")
        self._failed = True
        if type(index) is not int or index != self._index + 1:
            raise ValueError("skipped stereo slot")
        if type(loss) is not str or bool(loss) != (image is None):
            raise ValueError("ambiguous stereo availability")
        if image is None:
            self._clear()
            value = Reading(loss)
        else:
            if (
                type(stamp_ns) is not int
                or not 0 < stamp_ns < 2**63
                or type(bound_ns) is not int
                or not 0 <= bound_ns < 2**63
                or stamp_ns <= self._last_valid
            ):
                raise ValueError("invalid stereo exposure time")
            current = self._freeze(image)
            value = self._measure(index, stamp_ns, bound_ns, current)
            self._last = current
            self._last_valid = self._stamp = stamp_ns
            self._bound = bound_ns
        self._index = index
        self._failed = False
        return value
