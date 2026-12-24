"""Conditional reconstruction and genuinely prior-only one-exposure forecasts."""

from __future__ import annotations
import argparse
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from rover_replay.records import canonical, digest, parse
from . import conditions as C, dataset, metrics as M, predict, render, samples

MODES = ("conditional", "prior")
SPACING = 4
DENSE_STEP = 4
BLOCK = 32


def bank(points, models):
    """Require all methods to share the validated fit and development caches."""
    ids = {k: dataset.read(points / k, k)[1] for k in ("fit", "dev")}
    networks = {}
    for k in predict.KINDS:
        model = predict.Model.load(models / k, expected=ids)
        root = models / k
        meta = parse((root / "model.json").read_bytes())
        design = meta["recipe"]
        linear = k == "linear"
        epochs = parse((root / "epochs.json").read_bytes())
        wanted = [0] if linear else list(range(1, 21))
        if (
            model.kind != k
            or model.width != (0 if linear else 32)
            or design["seed"] != 2909
            or design["batch"] != 4096
            or design["penalty"] != 0.12
            or design["rate"] != 0.003
            or design["epochs"] != wanted[-1]
            or [r["epoch"] for r in epochs] != wanted
            or meta["selected"] != min(epochs, key=lambda r: r["nll"])
            or any(
                abs(v - meta["selected"][key]) > 5e-5
                for key, v in meta["replayed"].items()
            )
        ):
            raise ValueError("image model recipe or selection")
        networks[k] = model
    return networks


def empty(n):
    def blank(names):
        return np.zeros((n, len(M.ARMS), len(names)), np.float64)

    return dict(
        eligible=np.zeros(n, bool),
        source=np.zeros(n, np.int32),
        points=np.zeros(n, np.int32),
        dense=np.zeros(n, bool),
        common=np.zeros(n, np.int32),
        ray=blank(M.RAYS),
        image=blank(M.IMAGES),
    )


def per_query(features, past, query_from_source, models, dense):
    s, q = render.projectable(features, query_from_source)
    if not len(s):
        return None
    guesses = render.estimates(s, q, models)
    images = None
    if dense:
        images = M.canvases(s, q, query_from_source, guesses, past)
        # Every fourth source pixel is sampled for ray scores, including
        # dense frames. Preserve the original grid origin after filtering.
        keep = np.all((s.xy.astype(np.int32) - samples.RADIUS) % SPACING == 0, axis=1)
        s, q = s.subset(keep), q.subset(keep)
        guesses = render.estimates(s, q, models)
    return s, q, query_from_source, guesses, images


def observe(data, idx, features, previous, pose, models, dense, actual):
    """The predictor has no argument for the query image."""
    data["eligible"][idx] = True
    data["dense"][idx] = dense
    if dense:
        is_sampled = np.all(
            (features.xy.astype(np.int32) - samples.RADIUS) % SPACING == 0, axis=1
        )
        data["source"][idx] = is_sampled.sum()
    else:
        data["source"][idx] = len(features)
    result = per_query(features, previous, pose, models, dense)
    if result is None:
        return
    s, q, pose, estimates, images = result
    data["points"][idx] = len(s)
    if len(s):
        data["ray"][idx] = M.ray_errors(s, q, pose, estimates, previous, actual)
    if images is not None:
        pixels, errors = M.image_errors(images, previous, actual)
        data["common"][idx] = pixels
        if pixels:
            data["image"][idx] = errors


def experiment(stream, rows, models, *, progress=None):
    records = {k: empty(len(rows)) for k in MODES}
    start = time.perf_counter()
    for j, ((index, frame, prior, pose, target), row) in enumerate(
        zip(stream, rows, strict=True)
    ):
        if row["index"] != index:
            raise ValueError("view index")
        if row["reason"] == "capture_gap" or (prior is None and pose is None):
            continue
        dense = j % DENSE_STEP == 0
        features = samples.surface(frame, every=1 if dense else SPACING)
        # Future motion loss is deliberately not a veto on the prior forecast.
        for k, m in (("prior", prior), ("conditional", pose)):
            if m is not None:
                observe(
                    records[k], j, features, frame.left, m, models, dense, target.left
                )
        if progress and ((j + 1) % 50 == 0 or j + 1 == len(rows)):
            progress(f"{j + 1}/{len(rows)} in {time.perf_counter() - start:.1f}s")
    return records


def summarize(records, rows, shape):
    results = {}
    for name, data in records.items():
        ok = np.array(
            [
                (
                    r["reason"] is None
                    if name == "conditional"
                    else i > 0
                    and rows[i - 1]["reason"] is None
                    and r["reason"] != "capture_gap"
                )
                for i, r in enumerate(rows)
            ]
        )
        dense = ok & (np.arange(len(rows)) % DENSE_STEP == 0)
        points, source, common = data["points"], data["source"], data["common"]
        total = np.prod(shape)
        if (
            not np.array_equal(ok, data["eligible"])
            or not np.array_equal(dense, data["dense"])
            or np.any((points < 0) | (points > source) | (source > total))
            or np.any(source[~ok] != 0)
            or np.any((common < 0) | (common > total))
            or np.any(common[~dense] != 0)
            or np.any(data["ray"][points == 0] != 0)
            or np.any(data["image"][common == 0] != 0)
        ):
            raise ValueError("exposure coverage")
        results[name] = dict(
            eligible=int(ok.sum()),
            dense=int(dense.sum()),
            point_fraction=float(points.sum() / max(int(source.sum()), 1)),
            common_fraction=float(common.sum() / max(int(dense.sum() * total), 1)),
            rays=M.summarize(data["ray"], points, M.RAYS, block=BLOCK),
            images=M.summarize(data["image"], common, M.IMAGES, block=BLOCK),
        )
    return results


def run(source, conditions, points, models, split, out, *, verify=False):
    cv.setNumThreads(1)
    networks = bank(points, models)
    rows, signature = C.load(source, conditions, split)
    frames = C.windows(source, split, rows)
    records = experiment(
        frames, rows, networks, progress=lambda s: print(s, flush=True)
    )
    raw = dataset.pack(
        **{k + "_" + n: v for k, d in records.items() for n, v in d.items()}
    )
    scores = summarize(records, rows, C.devon.CAMERA.shape)
    result = dict(
        version=1,
        recording=C.identity(split),
        intervals=len(rows),
        conditions=signature,
        gaps=sum(r["reason"] == "capture_gap" for r in rows),
        artifacts={k: v.identity for k, v in networks.items()},
        arms=M.ARMS,
        rays=M.RAYS,
        images=M.IMAGES,
        spacing=SPACING,
        dense_step=DENSE_STEP,
        block=BLOCK,
        archive=digest(raw),
        opencv=cv.__version__,
        numpy=np.__version__,
        results=scores,
        code={
            p.name: digest(p.read_bytes())
            for p in map(
                Path, (__file__, M.__file__, render.__file__, predict.__file__)
            )
        },
    )
    dataset.writes(out / "frames.npz", raw, verify)
    body = canonical(result)
    dataset.writes(out / "report.json", body, verify)
    return digest(body)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "conditions", "points", "models", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    print(
        run(a.source, a.conditions, a.points, a.models, a.split, a.out, verify=a.verify)
    )


if __name__ == "__main__":
    main()
