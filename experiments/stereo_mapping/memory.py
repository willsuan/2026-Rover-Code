"""Causal order for measured updates and missing-camera prediction."""

from __future__ import annotations

from dataclasses import dataclass

from stereo_quality.data import Images
from . import geometry as g


@dataclass(frozen=True)
class Memory:
    pair: Images
    measured: g.Depth
    fused: g.Depth


@dataclass(frozen=True)
class Prediction:
    pose: g.Pose
    left_prior: g.Depth
    right_prior: g.Depth


def update(pair: Images, prediction: Prediction | None):
    """Allow the current pair to enter history only *after* scoring."""
    measured = g.measure(pair)
    posterior = (
        measured if prediction is None else g.fuse(measured, prediction.left_prior)
    )
    return Memory(pair, measured, posterior)


def predict(history: Memory, left):
    """Estimate motion and reproject both cameras. No target observation argument."""
    camera = history.pair.camera
    pose = g.locate(camera, history.pair.left, left, history.measured)
    step = pose.current_from_previous
    return Prediction(
        pose,
        g.project(camera, history.fused, step),
        g.project(camera, history.fused, g.right_from_left(camera) @ step),
    )


def single(history: Memory, pose: g.Pose):
    """Strong one-pair control, holding the pose and rasterizer fixed."""
    camera = history.pair.camera
    return g.project(
        camera, history.measured, g.right_from_left(camera) @ pose.current_from_previous
    )
