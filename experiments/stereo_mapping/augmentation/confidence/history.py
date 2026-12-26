"""Features from earlier measured depths, left-image health and current motion."""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from ... import geometry as g, memory, quality, rays
from .. import Timer, inference


LOCAL = ("log_odds", *rays.INPUT)
FRAME = (
    "mean",
    "contrast",
    "laplacian",
    "frame_difference",
    "coverage",
    "tracks",
    "inlier_fraction",
    "reprojection",
    "average_score",
)
PAST = tuple(
    f"{key}_{age}" for age in (1, 2, 3) for key in ("weight", "difference", "agreement")
)
FEATURES = LOCAL + FRAME + PAST


@dataclass(frozen=True)
class State:
    history: memory.Memory
    older: tuple = ()


@dataclass(frozen=True)
class Evidence:
    step: memory.Prediction | None
    older: tuple
    reason: str | None
    indices: np.ndarray | None
    rows: np.ndarray | None
    probability: np.ndarray | None
    timing: dict


def update(pair, evidence):
    if evidence is None or evidence.step is None:
        return State(memory.update(pair, None))
    return State(memory.update(pair, evidence.step), evidence.older)


def depth_features(camera, prior, sites):
    """Compare recent source measurements directly at each predicted right ray."""
    ids = sites.indices
    d = sites.data[:, quality.D]
    blocks = np.zeros((len(ids), len(PAST)), np.float32)
    right = g.right_from_left(camera)
    for age, (measured, relative) in enumerate(prior):
        old = g.project(camera, measured, right @ relative)
        weight = old.weight.ravel()[ids]
        delta = old.d.ravel()[ids] - d
        blocks[:, age * 3] = weight
        blocks[:, age * 3 + 1] = np.where(weight > 0, np.clip(delta, -3, 3), 0)
        blocks[:, age * 3 + 2] = (weight > 0) & (
            np.abs(delta) <= np.clip(0.06 * d, 0.35, 1)
        )
    return blocks


def observe(state, left, model):
    """No current right, condition ID, rendered depth or camera pose argument."""
    timer = Timer.start()
    observed = inference.observe(state.history, left)
    if observed.refusal:
        return Evidence(
            None,
            (),
            observed.refusal,
            None,
            None,
            None,
            dict(base=timer.milliseconds()),
        )
    step = observed.step
    sites = observed.features
    p = model.predict(sites.data).probability
    elapsed = timer.milliseconds()

    timer = Timer.start()
    pose = step.pose
    current = pose.current_from_previous
    recent = ((state.history.measured, current),) + tuple(
        (depth, current @ previous) for depth, previous in state.older
    )
    previous = state.history.pair
    prior = depth_features(previous.camera, recent, sites)
    laplacian = cv.Laplacian(left, cv.CV_32F)
    context = [
        left.mean(),
        left.std(),
        np.abs(laplacian).mean(),
        cv.absdiff(left, previous.left).mean(),
        len(p) / left.size,
        pose.tracks,
        pose.inliers / pose.tracks,
        pose.median_px,
        p.mean(),
    ]
    odds = np.clip(p, 1e-5, 1 - 1e-5)
    rows = np.empty((len(p), len(FEATURES)), np.float32)
    rows[:, 0] = np.log(odds / (1 - odds))
    rows[:, 1 : len(LOCAL)] = sites.data
    rows[:, len(LOCAL) : -len(PAST)] = context
    rows[:, -len(PAST) :] = prior
    return Evidence(
        step,
        recent[:2],
        None,
        sites.indices,
        rows,
        p,
        dict(base=elapsed, additional=timer.milliseconds()),
    )
