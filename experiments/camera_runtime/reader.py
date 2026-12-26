"""Use one registration and reuse the observed color hazard map within one request."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

import cv2 as cv
import numpy as np
from active_grasp import confirm, precise as P, tail
from arm_direct import estimate as E, reader as R
from grip_depth import clearance, pair_review
from grasp_revisit import recording
from near_surface import measure as M, screen as S
from rover_replay.records import canonical, digest, parse

MODES = ("reference", "memo", "color", "single")


@dataclass(frozen=True)
class ColorMap:
    """The stationary branch asks only for the color field."""

    basis: M.G.Basis
    active: object

    def obstacles(self, k):
        if k != "color":
            raise ValueError("only the color map was evaluated")
        return S.Observation.obstacles(self, k)

    def veto(self, k, reading):
        if k != "color":
            raise ValueError("only the color map was evaluated")
        return S.Observation.veto(self, k, reading)


def color_only(screen, pair, rgb, z):
    basis, features = M.measure(pair, rgb, z)
    # Preserve the range and validity checks for the temporal feature raster.
    M.statistic(features)
    network = screen.nets["color"]
    limit = screen.thresholds["color"]
    field = network(features[None])[0]
    if (
        network.variant != "color"
        or type(limit) is not float
        or not np.isfinite(limit)
        or field.shape != M.REGION.shape
        or not np.isfinite(field).all()
    ):
        raise ValueError("invalid calibrated color field")
    active = (field > limit) & M.REGION
    active.flags.writeable = False
    return ColorMap(basis, MappingProxyType({"color": active}))


def identity(pair, rgb, z):
    """Include every argument consumed by the registration and raster."""
    M.inputs(pair, rgb, z)
    basis = M.G.reference(pair)
    calibration = tuple(
        (v.image.focal, v.rig.rotation.tobytes(), v.rig.translation.tobytes())
        for v in pair
    )
    return basis, calibration, z.shape, rgb.tobytes(), z.tobytes()


class Request:
    """A single successful window. It cannot persist between review calls."""

    def __init__(self, screen, *, color):
        self.screen = screen
        self.height_key = screen.height_key
        self.color = color
        self.last = None

    def observe(self, pair, rgb, z):
        key = identity(pair, rgb, z)
        if self.last is None or key != self.last[0]:
            self.last = None
            result = (
                color_only(self.screen, pair, rgb, z)
                if self.color
                else self.screen.observe(pair, rgb, z)
            )
            self.last = (key, pair, result)
        return self.last[2]

    def window(self, n, rgb, z):
        if self.last is None or n not in (5, 9):
            raise ValueError("missing accepted camera evidence")
        key, pair, result = self.last
        color = rgb[:, :n]
        depth = z[:, :n]
        if key != identity(pair, color, depth):
            raise ValueError("changed camera evidence")
        return pair, color, depth, result


def finish(source, request, rgb, z, readers):
    """Keep the exact checks in arm_direct.estimate with the accepted camera pair."""
    if not source.proposed:
        return E.Scene.hold(source)
    pair, color, depth, observed = request.window(source.frames, rgb, z)
    if source.frames == 9:
        score = confirm.measure(pair, color, depth, {"grip": source})["grip"]
        source = confirm.verdict(source, score, "corroborated", readers.thresholds)
        if not source.proposed:
            return E.Scene.hold(source)
    measured = tail.observe(
        pair, color, depth, source.choice.pick, readers.bundle.model
    )
    estimates = {k: readers.offsets[k].apply(v) for k, v in measured.items()}
    est = estimates["learned"]
    keeper = P.balance(source, est)
    if not keeper.proposed:
        return E.Scene.hold(keeper)
    selected = keeper
    bank = (keeper,)
    poses, obs = (), np.empty((0, 2))
    if est is not None and abs(est.center_m) <= 0.040 and est.radius_m <= 0.012:
        poses, obs = P.envelope(
            clearance.cloud(pair), observed.obstacles("color"), keeper, est
        )
        selected = P.corrected(keeper, est.center_m, poses, obs)
        bank = R.C.options(selected, est, poses, obs, keeper)
    state, actions = E.encode(selected, bank, estimates, depth)
    return E.Scene(selected, bank, state, actions, tuple(poses), obs)


def observe(spec, rgb, z, readers, mode="single"):
    if mode not in MODES:
        raise ValueError("unknown camera execution path")
    if mode == "reference":
        return E.observe(spec, rgb, z, readers)
    b = readers.bundle
    request = Request(b.readers[2], color=mode != "memo")
    active = (*b.readers[:2], request)
    if mode != "single":
        scoped = replace(readers, bundle=replace(b, readers=active))
        return E.observe(spec, rgb, z, scoped)
    confirm.validate(readers.thresholds)
    if set(readers.offsets) != set(tail.METHODS):
        raise ValueError("incomplete release calibration")
    prior = P.policy.inspect(spec, rgb, z, active, b.model, b.limits, only="stationary")
    return finish(prior.decisions["stationary"], request, rgb, z, readers)


def review(folder, goal):
    """Return the original arm_direct.reader file format, including all choices."""
    q = R.marker(goal)
    source = folder / "capture.json"
    if source.stat().st_size > 100000:
        raise ValueError("camera metadata too large")
    raw = source.read_bytes()
    spec = parse(raw)
    rgb, z = pair_review.read_arrays(
        folder / "frames.npz", spec["sha256"], extended=True
    )
    readers = E.Readers.load()
    scene = observe(spec, rgb, z, readers)
    estimates = {}
    if scene.bank:
        for mode in R.MODES:
            selected = R.choose(scene, q, readers.model, mode)
            estimates[mode] = selected.record()
            if selected.radius_mm is not None:
                estimates[mode].update(
                    point_within_5=selected.accepted(False),
                    radius_within_5=selected.accepted(True),
                )
    return dict(
        format="camera-release-review-v1",
        scope="offline-diagnostic",
        approval=False,
        source=spec["source"],
        capture=digest(raw),
        calibration=readers.key,
        profile=E.PROFILE,
        marker_world_mm=q.tolist(),
        grip=recording.describe(scene.source),
        release_axes=R.C.axes(scene.source).tolist() if scene.bank else None,
        choices=estimates,
        templates=len(scene.bank),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--marker-mm", type=float, nargs=2, required=True, metavar=("X", "Y")
    )
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    cv.setNumThreads(1)
    result = review(a.capture, a.marker_mm)
    print(
        result["grip"]["outcome"],
        recording.save(a.output, canonical(result) + b"\n", a.verify),
    )


if __name__ == "__main__":
    main()
