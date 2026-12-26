"""Line-of-sight and endpoint checks for fixed, guard-refined surface hits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stereo_odometry.motion import invert
from ... import quarry
from ...cpu import predict
from .. import scan
from ..consensus import CANDIDATES, CONTEXT, compare as consensus
from ..views import projection
from . import COMMON, EXTRA, FRAMES, TRACE


@dataclass(frozen=True)
class Inspection:
    indices: np.ndarray
    estimates: dict
    measures: np.ndarray
    controls: dict
    inputs: dict
    elapsed: dict

    def raster(self, values):
        output = np.zeros(quarry.CAMERA.shape, values.dtype)
        output.ravel()[self.indices] = values
        return output


def per_frame(result, view):
    """Confidence and disagreement of raw source intersections on every candidate."""
    ev = result.evidence
    raw = result.sites
    ids = np.searchsorted(ev.indices, raw.indices)
    coarse = result.coarse.disparity.ravel()[ev.indices]
    robust = result.image("robust").ravel()[ev.indices]
    learn = result.image("learned").ravel()[ev.indices]
    count = np.count_nonzero(ev.values, axis=1)
    mass = ev.weights.sum(axis=1)
    agreed = np.zeros_like(mass)
    for offset in range(0, len(mass), 8192):
        part = slice(offset, offset + 8192)
        valid = ev.values[part] > 0
        consistent = np.abs(ev.values[part] - robust[part, None]) <= 1
        agreed[part] = np.sum(valid & consistent, axis=1)
    agreement = agreed / np.maximum(count, 1)
    gap = np.minimum(12, np.abs(robust - coarse))
    common = (view, robust, gap, np.log1p(mass), agreement)
    data = np.zeros((len(coarse), len(FRAMES)), np.float32)
    data[:, : len(common)] = np.column_stack(common)
    data[:, 5] = count

    def cue(key):
        return raw.data[:, len(CANDIDATES) + CONTEXT.index(key)]

    def difference(key):
        return np.minimum(12, np.abs(raw.data[:, CANDIDATES.index(key)] - robust[ids]))

    data[ids, 6:] = np.column_stack(
        (
            cue("near_fraction"),
            cue("front_fraction"),
            cue("winning_weight"),
            cue("close_support"),
            cue("residual"),
            cue("front_edge"),
            cue("guarded_edge"),
            difference("median"),
            difference("front"),
            difference("weighted"),
            difference("nearest"),
            difference("single_guarded"),
            np.minimum(12, np.abs(learn[ids] - robust[ids])),
        )
    )
    confidence = agreement * (mass / (1 + mass)) / (1 + 0.2 * gap)
    return (
        dict(coarse=coarse, robust=robust, learned=learn),
        data,
        confidence.astype(np.float32),
    )


def channels(measures, frame):
    def cue(name):
        return measures[:, TRACE.index(name)]

    common = np.column_stack(
        (
            frame[:, :5],
            cue("support"),
            cue("clear"),
            np.log1p(cue("confidence")),
            cue("alignment"),
            np.log1p(cue("precision")),
            np.log1p(cue("peak")),
            cue("rms"),
            np.abs(cue("step")),
        )
    )
    if common.shape[1] != len(COMMON):
        raise ValueError("missing endpoint channel")
    extended = {
        name: np.column_stack((common, *(cue(key) for key in keys)))
        for name, keys in EXTRA.items()
    }
    precision = cue("precision")
    physical = (
        cue("support")
        * precision
        / (precision + 0.05)
        * (0.2 + 0.8 * cue("minimum") / (0.5 + cue("minimum")))
        / (1 + cue("crossings") + 3 * cue("clear") + 2 * cue("rms"))
    )
    return extended, physical


def inspect(survey, camera_from_map, view_model, depth_models):
    import _ray_visibility

    start = predict.timestamp()
    result = consensus.forecast(survey.maps, camera_from_map, depth_models)
    packed = predict.timestamp()
    mapped = result.coarse
    ids = result.evidence.indices
    if not len(ids):
        return None
    data = projection.features(
        survey.maps.coarse, survey.prior, mapped, camera_from_map, quarry.CAMERA
    )
    within = np.searchsorted(np.flatnonzero(mapped.support), ids)
    features = np.ascontiguousarray(data[within])
    view = view_model.predict(features)
    prior = survey.prior[mapped.winner.ravel()[ids]]
    estimates, frame, agreement = per_frame(result, view)
    ready = predict.timestamp()
    measured_from_query = survey.measured_from_map @ invert(camera_from_map)
    trace = _ray_visibility.trace(
        scan.transforms(measured_from_query),
        scan.calibration(quarry.CAMERA),
        survey.depth,
        survey.weight,
        ids.astype(np.int32),
        estimates["robust"],
    )
    traced = predict.timestamp()
    if trace.shape != (len(ids), len(TRACE)) or not np.isfinite(trace).all():
        raise ValueError("invalid line-of-sight evidence")
    estimates["corrected"] = np.maximum(
        0.1, estimates["robust"] + trace[:, TRACE.index("step")]
    )
    extensions, physical = channels(trace, frame)
    controls = dict(prior=prior, view=view, agreement=agreement, physical=physical)
    inputs = dict(refit=features, frames=frame, **extensions)
    if any(
        v.shape != (len(ids), 19) or not np.isfinite(v).all() for v in inputs.values()
    ):
        raise ValueError("invalid ranking features")
    done = predict.timestamp()
    elapsed = dict(
        proposals=predict.duration(start, packed),
        view=predict.duration(packed, ready),
        trace=predict.duration(ready, traced),
        checks=predict.duration(traced, done),
        inspection=predict.duration(start, done),
    )
    return Inspection(ids, estimates, trace, controls, inputs, elapsed)
