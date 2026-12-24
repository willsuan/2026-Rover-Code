"""Pair predictions by scene across one-frame methods and the five-frame reference."""

from __future__ import annotations
import argparse
from pathlib import Path

import cv2
import numpy as np
from hazard_map import analytic, blocks, dataset, metrics, predict, world
from hazard_map.evaluate import PARTS, inputs
from rover_replay.records import canonical, digest, seal

from . import cache, select


def paired(rows, samples=4000):
    """Aggregate within resampled scenes first. Keep sparse denominators undefined."""
    names = list(rows)
    n = len(rows["rays"])
    if n == 0 or any(x.shape != (n, 11) for x in rows.values()):
        raise ValueError("scene counts")
    obs = np.stack(list(rows.values()), axis=1).astype(float)
    result = np.empty((samples + 1, len(names), 11))
    rng = np.random.default_rng(459613)
    result[0] = obs.sum(0)
    for i in range(1, samples + 1, 128):
        size = min(128, samples + 1 - i)
        idx = rng.integers(n, size=(size, n)) + n * np.arange(size)[:, None]
        freq = np.bincount(idx.ravel(), minlength=size * n).reshape(size, n)
        result[i : i + size] = (freq @ obs.reshape(n, -1)).reshape(size, len(names), 11)
    out = {}
    for metric, a, b in (
        ("iou", 0, 1),
        ("recall", 0, 2),
        ("precision", 0, 3),
        ("flat_alarm", 5, 6),
        ("edge", 7, 8),
        ("far", 9, 10),
    ):
        m = np.divide(
            result[:, :, a],
            result[:, :, b],
            out=np.full(result.shape[:2], np.nan),
            where=result[:, :, b] > 0,
        )
        for j, k in enumerate(names):
            if k == "rays":
                continue
            delta = m[:, names.index("rays")] - m[:, j]
            out["rays_vs_" + k + "." + metric] = dict(
                value=float(delta[0]) if np.isfinite(delta[0]) else None,
                interval95=np.quantile(delta[1:], [0.025, 0.975]).tolist()
                if np.isfinite(delta[1:]).all()
                else None,
            )
    return out


def agree(model, data):
    ref = dict(model.meta["context"])
    actual = dataset.context(data.spec)
    # Training and held scenes differ by seed by design.
    ref.pop("seed")
    actual.pop("seed")
    if ref != actual:
        raise ValueError("survey feature version")


def align(d, ref, part, pilot):
    if (
        d.spec["part"] != part
        or ref.spec["part"] != part
        or d.spec["source"] != ref.spec["source"]
        or d.spec["seed"] != ref.spec["seed"]
        or d.spec["seed"] != (903127 if pilot else 773091)
        or d.spec["groups"] != (96 if pilot else world.PARTS[part][0])
        or not np.array_equal(d.single, ref.single)
        or not np.array_equal(d.height, ref.height)
    ):
        raise ValueError("unpaired image, partition or terrain")


def infer(m, d):
    agree(m, d)
    outputs = []
    for i in range(0, len(d.height), 8):
        idx = slice(i, i + 8)
        outputs.append(m.batch(d.features[idx], d.observed[idx]))
    return tuple(
        np.concatenate([getattr(o, k) for o in outputs]) for k in ("raised", "height")
    )


def compare(models, d, rule, ref, reference):
    yield "single", analytic.original(d.single), d.single[:, 0].clip(0.0, 0.20)
    yield "tuned", *analytic.apply(d.features, rule)
    for name, m in models.items():
        yield name, *infer(m, d)
    yield "five", *infer(reference, ref)


def reference_model(images, prior, trained):
    ref = predict.Model.load(trained / "context")
    for part in ("fit", "dev"):
        spec, _, key = dataset.catalog(prior, part)
        doc = cache.catalog(images, part)[0]
        if (
            spec["source"] != doc["source"]
            or ref.meta[part] != key
            or ref.kind != "context"
            or dataset.context(spec) != ref.meta["context"]
        ):
            raise ValueError("five-frame reference training data")
    return ref


def evaluate(
    source,
    images,
    folder,
    prior,
    trained,
    five,
    out,
    *,
    pilot=False,
    verify=False,
    progress=None,
):
    def publish(path, raw):
        if verify:
            if path.read_bytes() != raw:
                raise ValueError("changed survey results " + path.name)
        else:
            seal(path, raw)

    selection, models, key = select.load(folder, pilot)
    for part in ("fit", "dev"):
        if selection[part] != cache.catalog(images, part)[2]:
            raise ValueError("wrong development selection")
    reference = reference_model(images, prior, trained)
    parts = {}
    for part in PARTS:
        d = cache.read(images, part, baseline=True)
        ref = inputs(source, five, part)
        align(d, ref, part, pilot)
        scores, rows, masks = {}, {}, {}
        for name, raised, height in compare(
            models, d, selection["geometry"]["rule"], ref, reference
        ):
            supported = ref.fused[:, 1] > 0 if name == "five" else d.single[:, 1] > 0
            scores[name], rows[name] = metrics.score(
                d.height, supported, raised, height
            )
            masks[name] = np.packbits(raised, axis=-1)
        blob = blocks.encode({**masks, **{"metrics_" + k: v for k, v in rows.items()}})
        publish(out / (part + ".npz"), blob)
        parts[part] = dict(
            capture=d.spec["source"],
            single=d.identity,
            five=ref.identity,
            n=len(d.height),
            unknown=int((~d.observed).sum()),
            unknown_five=int((~ref.observed).sum()),
            scores=scores,
            differences=paired(rows),
            archive=digest(blob),
        )
        if progress:
            progress(
                str(
                    (
                        part,
                        {
                            k: round(v["iou"]["value"] or 0, 5)
                            for k, v in scores.items()
                        },
                    )
                )
            )
        del d, ref
    doc = dict(
        format="single-results-1",
        scope="synthetic",
        pilot=pilot,
        selection=key,
        reference=reference.identity,
        parts=parts,
        numpy=np.__version__,
        opencv=cv2.__version__,
        code={
            p.name: digest(p.read_bytes())
            for p in (Path(__file__), Path(metrics.__file__), Path(select.__file__))
        },
    )
    raw = canonical(doc) + b"\n"
    publish(out / "results.json", raw)
    return digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "images", "folder", "prior", "trained", "five", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(evaluate(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
