"""Constrained-motion pipeline for measuring the value of the two extra pose solvers."""

from __future__ import annotations

from dataclasses import replace
import io
from pathlib import Path

import cv2
import numpy as np

from rover_replay.records import digest, parse, canonical
from stereo_odometry import motion as M
from . import optical as O, geometry as G, photometric as P, fusion as F, online as R

OPTIONS = ("gyro", "paired")
ALL = ("full", *OPTIONS)


def retained(name):
    if name not in ALL:
        raise ValueError("unknown image variant")
    return {"gyro": (2,), "paired": (2, 3), "full": (0, 1, 2, 3)}[name]


def mask(images, name):
    indices = retained(name)
    if images.shape[-2:] != (4, O.WIDTH):
        raise ValueError("image evidence shape")
    out = np.zeros_like(images)
    out[..., indices, :] = images[..., indices, :]
    return out


def narrow(panel, name):
    x = panel.measurements
    return replace(panel, measurements=dict(x, images=mask(x["images"], name)))


class Reduced(O.Observer):
    """Retain the same corners, disparities and rejection tests as the full run."""

    def __init__(self, mount, name):
        if name not in OPTIONS:
            raise ValueError("solver variant")
        super().__init__(mount)
        self.active = retained(name)

    def observe(self, index, image, imu):
        if self._frame is None or not isinstance(imu, G.Interval):
            raise ValueError("missing observation boundary")
        before = self._frame.pair
        self._frame = self._take(index, image)
        after = self._frame.pair
        result = np.zeros((len(O.SOLVERS), O.WIDTH), "f4")
        quality = np.zeros(O.QUALITY, "f4")
        reasons = ["excluded"] * len(O.SOLVERS)

        def missing(reason):
            for k in self.active:
                reasons[k] = reason
            return O.Report(result, quality, tuple(reasons))

        if before is None or after is None:
            return missing("missing_exposure")
        h = self.mount.usable_rows
        for j, frame in enumerate((before, after)):
            left = frame.image.left[:h]
            quality[3 * j : 3 * j + 3] = (
                left.mean(),
                left.std(),
                (frame.stereo[:h] > 1.5).mean(),
            )
        try:
            tracks = self.matcher.tracks(before, after)
        except M.Lost as error:
            return missing(str(error))
        quality[6:] = len(tracks), np.median(tracks.fb)
        try:
            initial = G.evaluate(self.mount, tracks, imu, "gyro")
        except (M.Lost, cv2.error, np.linalg.LinAlgError) as error:
            reasons[2] = (
                str(error) if isinstance(error, M.Lost) else type(error).__name__
            )
            if 3 in self.active:
                reasons[3] = "no_initial_transform"
            return O.Report(result, quality, tuple(reasons))
        try:
            result[2] = O.collect(self.mount, tracks, initial)
            reasons[2] = ""
        except (M.Lost, cv2.error, np.linalg.LinAlgError) as error:
            reasons[2] = (
                str(error) if isinstance(error, M.Lost) else type(error).__name__
            )
        if 3 in self.active:
            try:
                z, gain, res = P.refine(self.mount, tracks, imu, before, after, initial)
                result[3] = O.collect(self.mount, tracks, z, gain, res)
                reasons[3] = ""
            except (M.Lost, cv2.error, np.linalg.LinAlgError) as error:
                reasons[3] = (
                    str(error) if isinstance(error, M.Lost) else type(error).__name__
                )
        return O.Report(result, quality, tuple(reasons))


def track(name, mode, mount, up, first, gate):
    if name == "full":
        return R.Track(mode, F.PRIMARY, mount, up, first, gate)
    t = R.Track(mode, F.PRIMARY, mount, up, None, gate)
    t._observer = Reduced(mount, name)
    t._observer.start(first)
    return t


def load(root, name, sources, *, pilot=False):
    if name not in OPTIONS:
        raise ValueError("unexpected image variant")
    path = Path(root) / name
    meta = (path / "model.json").read_bytes()
    info = parse(meta)
    raw = (path / "coefficients.npz").read_bytes()
    if (
        info["format"] != "reduced-gate-1"
        or info["scope"] != "synthetic"
        or info["method"] != name
        or info["pilot"] is not pilot
        or info["code"]["lean"] != digest(Path(__file__).read_bytes())
        or info["local"] != R.local_identity()
        or info["sources"] != sources
        or info["curve"] != digest((path / "epochs.json").read_bytes())
        or info["weights"] != digest(raw)
        or canonical(info) + b"\n" != meta
    ):
        raise ValueError("inconsistent camera ablation")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        if len(z.files) != len(set(z.files)):
            raise ValueError("duplicate arrays")
        return F.Model(F.PRIMARY, dict(z), digest(meta))
