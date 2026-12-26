"""Evaluate the same plate fit against two independently surveyed witness locations."""

from __future__ import annotations
from dataclasses import replace
from functools import cached_property
from math import hypot, sqrt
import cv2 as cv
import numpy as np
from release_reference import observer as A
from table_witness import measure as M, fixture as F, plane

from .placement import NATIVE

EXTRA = ("partial", "occlusion", "adaptive")
METHODS = (*A.METHODS, *EXTRA)


def evidence(views, plate, centers, *, partial=False):
    """Plate location is never estimated from its independent check marks."""
    if plate.candidate is None:
        return plate
    values = [v.centers() for v in views]
    common = set(values[0]) & set(values[1]) & set(M.WITNESS)
    if len(common) < (1 if partial else 2):
        return replace(plate, decision="hold", reason="missing_witness")
    fit = plate.estimate
    error = max(
        hypot(*(fit.apply(m[k]) - xy))
        for m in values
        for k, xy in zip(M.WITNESS, centers, strict=True)
        if k in m
    )
    if error > 1.5:
        return replace(
            plate, decision="hold", reason="witness_mismatch", max_witness_mm=error
        )
    scale = 0.16 + sqrt(
        plate.rms_mm**2 / len(plate.support)
        + (plate.camera_gap_mm / 2) ** 2
        + plate.leave_one_out_mm**2
        + (error / 2) ** 2
    )
    return replace(plate, scale_mm=scale, max_witness_mm=error)


def support(camera, frames, center):
    """Use measured range support above the expected mark, never a geometry ID."""
    height, xy, projection = plane.geometry_grid(camera)
    area = (np.abs(xy - center) <= M.SIDE_MM / 2 + 1).all(axis=2)
    valid = area & (np.isfinite(frames).sum(0) >= 3)
    count = int(valid.sum())
    if count < 12:
        return dict(valid=count, above=0, largest=0, reason="sparse")
    z = np.nanmedian(frames[:, valid], axis=0)
    above = np.zeros(valid.shape, np.uint8)
    above[valid] = (height + projection[valid] * z) * 1000 >= 9
    _, _, stats, _ = cv.connectedComponentsWithStats(above, connectivity=8)
    largest = int(stats[1:, cv.CC_STAT_AREA].max(initial=0))
    return dict(
        valid=count,
        above=int(above.sum()),
        largest=largest,
        reason="obstructed" if largest >= max(4, 0.06 * count) else "unexplained",
    )


class Review(A.Review):
    def __init__(self, *args, centers=NATIVE):
        super().__init__(*args)
        p = np.asarray(centers)
        if p.shape != (2, 2) or p.dtype.kind not in "iuf" or not np.isfinite(p).all():
            raise ValueError("two finite surveyed centers required")
        self.centers = tuple(tuple(x) for x in centers)

    def reuse(self, other):
        """Only the auxiliary images changed. Copy common depth fits locally."""
        if (
            self.cameras != other.cameras
            or self.depth is not other.depth
            or self.q != other.q
            or not np.array_equal(self.goal, other.goal)
            or self.profile is not other.profile
            or self.jaw != other.jaw
        ):
            raise ValueError("changed shared depth observation")
        self.index = other.index.copy()
        self.frames = [v.copy() for v in other.frames]

    @cached_property
    def marks(self):
        if self.images is None:
            return (), M.Evidence("hold", "missing_images")
        if len(self.images) != 2 or np.array_equal(*self.images):
            raise ValueError("expected two separate surveyed images")
        views = tuple(
            M.view(c, M.decode(x))
            for c, x in zip(self.cameras, self.images, strict=True)
        )
        plate = M.assess(views, witnesses=False)
        self.plate = plate
        return views, evidence(views, plate, self.centers)

    @cached_property
    def rescued(self):
        return evidence(self.marks[0], self.plate, self.centers, partial=True)

    @cached_property
    def occlusion(self):
        change = self.plate.candidate
        if change is None:
            return []
        missing = []
        for i, v in enumerate(self.marks[0]):
            camera = F.shift(self.cameras[i], change)
            for k, xy in zip(M.WITNESS, self.centers, strict=True):
                if k not in v.centers():
                    missing.append(
                        dict(eye=i, code=k, **support(camera, self.depth[i], xy))
                    )
        return missing

    def decide(self, method):
        if method not in EXTRA:
            return super().decide(method)
        if method == "adaptive":
            if self.plate.candidate is None:
                return A.withheld(self.plate.reason)
            if not plane.passed(self.planes):
                return A.withheld("plane")
            j, raw = self.frame(M.Change(), arm=True)
            if raw["arm"]["reason"] == "consistent":
                return self.accept(j)
            method = "occlusion"
        strict = super().decide("independent")
        if strict["reason"] != "missing_witness":
            return strict
        if self.rescued.candidate is None:
            return A.withheld(self.rescued.reason)
        if not plane.passed(self.planes):
            return A.withheld("plane")
        if not self.profile or not self.profile.table.strict(self.rescued):
            return A.withheld("registration_radius")
        if method == "occlusion":
            for v in self.occlusion:
                if v["reason"] != "obstructed":
                    return A.withheld(v["reason"])
        j, frame = self.frame(self.rescued.candidate, arm=True)
        if frame["arm"]["reason"] != "consistent":
            return A.withheld("arm_" + frame["arm"]["reason"], j)
        return self.accept(j)

    def result(self, *, detailed=False):
        data = super().result(detailed=detailed)
        data["methods"].update({k: self.decide(k) for k in EXTRA})
        return dict(data, occlusion=self.occlusion)
