"""One causal refinement stream. The refined edges supplement the original ones."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import numpy as np

from ground_motion import plane, rig_check as rig
from keyframe_motion import edges as E
from stereo_quality.data import Images
from visual_motion import profile, imu
from visual_motion.reacquire import alignment, fast_plane, metric, spectrum, features
from . import direct

CONTEXT = (
    "roll",
    "pitch",
    "height",
    "spread_roll",
    "spread_pitch",
    "spread_height",
    "accepted",
    "estimates",
    "age",
)
LOCAL = (*direct.FEATURES, "extra_x", "extra_y", "strength", "margin")


def plane_from_pair(pixels, orientation, fast):
    if fast:
        return fast_plane.single(pixels, orientation)
    mount = profile.load()[1]
    up = orientation[2]
    if (rig.grid()[2] @ rig.nominal(up)).min() < 1.0:
        return None
    result = rig.observe(Images(mount.calibration, *pixels), up)
    if result.plane is None or abs(result.vertical_px) > 0.25:
        return None
    try:
        return alignment.recover(mount, result.plane, up)
    except rig.Insufficient:
        return None


class Surface:
    """Temporary flat-ground hypothesis. It may reflect suspension or terrain."""

    def __init__(self, fast):
        self._history = deque(maxlen=5)
        self._fast = fast
        self._due = 0
        self._count = 0

    def update(self, index, obs):
        if obs is not None and (index >= self._due or self._count < 3):
            self._count += 1
            self._due = index + 8
            try:
                p = plane_from_pair(obs.pixels, obs.orientation, self._fast)
            except np.linalg.LinAlgError:
                p = None
            if p is not None and np.max(abs(p)) < 0.09:
                self._history.append((index, p))
        while self._history and index - self._history[0][0] > 40:
            self._history.popleft()
        summary = np.zeros(len(CONTEXT))
        if self._history:
            age = index - self._history[-1][0]
            values = np.stack([x for _, x in self._history])
            center = np.median(values, axis=0)
            spread = np.median(abs(values - center), axis=0)
            ok = age <= 12 and np.all(spread < [0.012, 0.012, 0.015])
            summary[:] = [*center, *spread, float(ok), len(values), age * 0.1]
        return summary


@dataclass(frozen=True)
class Frame:
    observation: E.Observation
    images: tuple


@dataclass(frozen=True)
class Additional:
    plane: np.ndarray
    refinement: np.ndarray
    fine: np.ndarray
    refined: np.ndarray


def match(before, now, delta, mount, recenter, fast):
    """Compare around a broad nominal solution, even after missing frames."""
    u = before.observation
    e = E.query(u, now.observation)
    turn = E.turn(u.pose[2])[:2, :2]
    original = e.prior + turn.T @ delta
    if np.linalg.norm(original) > min(2.60, 0.145 * e.blocks + 0.08):
        raise plane.Lost("coarse prediction out of range")
    initial = original
    best = margin = 0.0
    if recenter:
        shifted = replace(e, prior=initial)
        alternative = spectrum.match(metric.grids(shifted, mount=mount))
        p = alternative.both
        if features.accepted(alternative) and np.linalg.norm(p.shift) <= 0.18:
            initial = initial + p.shift
            best = p.best
            margin = p.margin
    if np.linalg.norm(initial) > min(2.60, 0.145 * e.blocks + 0.08):
        raise plane.Lost("recentered prediction out of range")
    fit = direct.align(
        before.images,
        now.images,
        e.rotations,
        initial,
        mount,
        recentered=best > 0.0,
        fast=fast,
    )
    if np.linalg.norm(fit.displacement) > 0.145 * e.blocks + 0.08:
        raise plane.Lost("refined prediction out of range")
    evidence = np.r_[fit.evidence, fit.displacement - original, best, margin]
    return turn @ (fit.displacement - e.prior), evidence


def make_frame(index, pose, orientation, pair):
    pixels = E.observer.snapshot(pair)
    if pixels is None:
        return None
    frame = E.Observation(index, pose.copy(), orientation, pixels)
    return Frame(frame, direct.images(pixels))


class Reader:
    """Reuses the validated coarse measurements. Keep at most 1.2 s of stereo."""

    def __init__(self, up, first, *, fast=True):
        self._frames = {}
        self._index = 0
        self._failed = False
        self._fast = fast
        self._surface = Surface(fast)
        start = make_frame(0, np.zeros(3), imu.level(up), first)
        if start is not None:
            self._frames[0] = start
            self._surface.update(0, start.observation)

    def step(self, obs, frame):
        if self._failed:
            raise ValueError("aborted precision stream")
        self._failed = True
        i = obs.index
        if (
            E.natural(i, 1, E.L.MAX_BLOCKS) != self._index + 1
            or obs.delivered != (frame is not None)
            or (i % 2 and frame is not None)
            or obs.pose.shape != (3,)
            or obs.body.shape != (E.BODY,)
            or obs.edges.anchor.shape != (2,)
            or obs.edges.delta.shape != (2, 2)
            or obs.edges.valid.shape != (2,)
            or obs.edges.anchor.dtype.kind != "i"
            or obs.edges.valid.dtype != bool
            or not np.isfinite(obs.pose).all()
            or not np.isfinite(obs.body).all()
            or not np.isfinite(obs.edges.delta).all()
            or (obs.edges.anchor < -1).any()
            or (obs.edges.valid & (obs.edges.anchor < 0)).any()
            or obs.edges.delta[~obs.edges.valid].any()
        ):
            raise ValueError("inconsistent stereo measurements")
        z = Additional(
            np.zeros(len(CONTEXT)),
            np.zeros((2, len(LOCAL))),
            np.zeros((2, 2)),
            np.zeros(2, bool),
        )
        if i % 2 == 0:
            self._frames = {k: v for k, v in self._frames.items() if i - k <= E.MAXIMUM}
            previous = max(self._frames, default=-1)
            short, long = obs.edges.anchor
            if (short >= 0 and short != previous) or (
                long >= 0 and (long != i - E.LONG or long >= previous)
            ):
                raise ValueError("invalid refinement schedule")
            orientation = E.turn(obs.pose[2]) @ imu.level(obs.body[6:9])
            current = make_frame(i, obs.pose, orientation, frame)
            curve = self._surface.update(i, current.observation if current else None)
            z.plane[:] = curve
            if current is not None:
                change = curve[:3] if curve[6] else np.zeros(3)
                recenter = bool(np.any(abs(change) > [0.016, 0.016, 0.022]))
                mount = alignment.adjusted(profile.load()[1], change)
                for k, j in enumerate(obs.edges.anchor):
                    if j < 0:
                        continue
                    if j not in self._frames:
                        raise ValueError("unseen refinement anchor")
                    if not obs.edges.valid[k]:
                        continue
                    try:
                        d, info = match(
                            self._frames[j],
                            current,
                            obs.edges.delta[k],
                            mount,
                            recenter,
                            self._fast,
                        )
                    except (plane.Lost, np.linalg.LinAlgError):
                        continue
                    z.refinement[k] = info
                    z.fine[k] = d
                    z.refined[k] = True
                self._frames[i] = current
            elif (obs.edges.anchor >= 0).any():
                raise ValueError("match on absent camera")
        elif (obs.edges.anchor >= 0).any():
            raise ValueError("unscheduled constraint")
        self._index = i
        self._failed = False
        return z


def arrays(rows):
    return {
        k: np.stack([getattr(v, k) for v in rows]) for k in Additional.__annotations__
    }


def replay(start_up, frames, obs, *, fast=True):
    reader = Reader(start_up, frames[0], fast=fast)
    return arrays(
        [
            reader.step(x, f if x.index % 2 == 0 else None)
            for x, f in zip(obs, frames[1:], strict=True)
        ]
    )
