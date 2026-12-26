"""Fit residuals using only the published steering experiment as development."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from corridor_study import paths, surface
from rover_replay.records import canonical, digest, seal
from visual_motion.reacquire import drive

from . import model


def reference_box(patch, pose):
    """Bounding rectangle in the true parked frame, for supervision only."""
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = patch.x - x, patch.y - y
    u, v = c * dx + s * dy, c * dy - s * dx
    a = abs(c) * patch.half_length + abs(s) * patch.half_width
    b = abs(c) * patch.half_width + abs(s) * patch.half_length
    return np.array([u - a, v - b, u + a, v + b, patch.height])


def paired_blocks(estimated, truth):
    """Greedy one-to-one matching within 35 cm, closest centers first."""

    def center(x):
        return 0.5 * (x[:2] + x[2:4])

    distances = sorted(
        (float(np.linalg.norm(center(raw) - center(target))), i, j)
        for i, (raw, _) in enumerate(estimated)
        for j, target in enumerate(truth)
    )
    used, assigned = set(), set()
    for distance, i, j in distances:
        if distance < 0.35 and i not in used and j not in assigned:
            raw, features = estimated[i]
            yield features, truth[j] - raw
            used.add(i)
            assigned.add(j)


def reference_motion(route, origin, summary, poses):
    """Fit ordinary tracking distortion, excluding stops and large deviations."""
    if (
        summary["declined"]
        or summary["impact"]["first_ms"] is not None
        or summary["end_m"] > 0.20
    ):
        return None
    shift = np.array([summary["knots_m"]])
    nominal = paths.geometry(route, shift).path
    plan = surface.camera_frame(nominal, origin)[0]
    actual = surface.camera_frame(poses[None], poses[0])[0]
    # Interpolate along forward progress, discarding duplicate stations
    # from backwards motion by retaining their final sample.
    progress = np.maximum.accumulate(actual[:, 0])
    keep = np.r_[np.diff(progress) > 0, True]
    stations = np.linspace(0, plan[-1, 0], paths.SAMPLES)
    aligned = np.stack(
        [np.interp(stations, progress[keep], col[keep]) for col in actual.T], axis=1
    )
    delta = aligned[:, 1:] - plan[:, 1:]
    if np.abs(delta).max() > 0.38:
        return None
    return model.motion_features(route, shift, origin)[0], delta


def fit_edges(x, y):
    """Robust multivariate ridge. Downweight extreme joint residuals."""
    scale = np.array([0.030, 0.025, 0.040, 0.025, 0.010])
    penalty = np.diag([0.01] + [10.0] * (x.shape[1] - 1))
    weight = np.ones((len(y), 1))
    for _ in range(4):
        beta = np.linalg.solve(x.T @ (weight * x) + penalty, x.T @ (weight * y))
        norm = np.linalg.norm((y - x @ beta) / scale, axis=1)
        weight = 1.0 / np.maximum(1.0, norm[:, None] / 3.0)
    return beta


def fit_tracking(x, y):
    """Share one set of motion features across all position and yaw heads."""
    beta = np.linalg.solve(
        x.T @ x + 0.6 * np.eye(model.MOTION), x.T @ y.reshape(len(x), -1)
    )
    return beta.reshape(model.MOTION, paths.SAMPLES, 2)


def diagnostics(rows, fit):
    # The two blocks have both been inspected. This is development error.
    a, b = rows
    x, y = (np.stack(col) for col in zip(*a))
    u, v = (np.stack(col) for col in zip(*b))
    beta = fit(x, y)
    out = np.tensordot(u, beta, axes=1)
    axes = tuple(range(y.ndim - 1))

    def mae(data):
        return np.abs(data).mean(axis=axes).tolist()

    info = dict(fit=len(a), check=len(b), raw_mae=mae(v), fitted_mae=mae(v - out))
    return fit(np.concatenate([x, u]), np.concatenate([y, v])), info


def train(archives, suite):
    """Truth and simulation enter only this training path and the scorer."""
    block_data = []
    motion_data = []
    sources = {}
    for part in ("combined", "repeat"):
        repo = drive.store(archives, part, "selected", suite)
        sources[part] = repo.inventory()[1]
        rows, motion = [], []
        for row, data in repo.read():
            obs = {k: v[0] for k, v in data.items()}
            course, _ = drive.S.course(repo.recipe["seed"], "combined", row["index"])
            view = drive.stereo.measure.read(obs["pair"])
            prediction = suite.survey.models["agreement"].predict(view)
            boxes = list(model.components(prediction.risk, prediction.height))
            labels = [reference_box(p, obs["poses"][0]) for p in course.ground.patches]
            rows.extend(paired_blocks(boxes, labels))
            example = reference_motion(
                course.route,
                obs["origin"],
                row["arms"][drive.METHOD]["summary"],
                obs["poses"],
            )
            if example is not None:
                motion.append(example)
        block_data.append(rows)
        motion_data.append(motion)
    edges, terrain = diagnostics(block_data, fit_edges)
    tracking, motion = diagnostics(motion_data, fit_tracking)
    return dict(
        format=model.FORMAT,
        scope="synthetic",
        sources=sources,
        selection=suite.survey.key,
        predictor=digest(Path(model.__file__).read_bytes()),
        trainer=digest(Path(__file__).read_bytes()),
        development=dict(terrain=terrain, tracking=motion),
        edges=edges.tolist(),
        tracking=tracking.tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("height", "survey", "reader", "archives", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(30)
    suite = drive.Setup.open(args.height, args.survey, args.reader)
    doc = train(args.archives, suite)
    data = canonical(doc) + b"\n"
    if args.verify:
        if data != args.out.read_bytes():
            raise ValueError("residual training changed")
    else:
        seal(args.out, data)
    print(doc["development"])
    print(digest(data))


if __name__ == "__main__":
    main()
