"""Compare frozen terrain estimators using independently generated cameras."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import cv2

from rover_replay.records import canonical, digest, seal
from . import analytic, blocks, corpus, dataset, metrics, predict as p

PARTS = ("test", "oblique", "corrupted")


def inputs(source, cache, part):
    capture, entries, key = corpus.catalog(source, part)
    d = dataset.read(cache, part, baselines=True)
    if d.spec != dataset.recipe(capture, key):
        raise ValueError("cache refers to different sensor recipe")
    for e in entries:
        ix = slice(e["first"], e["first"] + e["count"])
        samples = blocks.load(source / part / e["name"], e, corpus.check)
        if not np.array_equal(samples["height"], d.height[ix]):
            raise ValueError("changed terrain targets")
    return d


def compare(models, d, rule):
    for key in ("single", "fused"):
        a = getattr(d, key)
        yield key, analytic.original(a), a[:, 0].clip(0.0, 0.20)
    z = analytic.apply(d.features, rule)
    yield "tuned", *z
    for name, m in models.items():
        if dataset.context(d.spec) != m.meta["context"]:
            raise ValueError("terrain feature context")
        batches = []
        for first in range(0, len(d.height), 8):
            ix = slice(first, first + 8)
            batches.append(m.batch(d.features[ix], d.observed[ix]))
        yield (
            name,
            np.concatenate([b.raised for b in batches]),
            np.concatenate([b.height for b in batches]),
        )


def evaluate(source, cache, folder, out, *, verify=False, progress=None):
    def publish(path, data):
        if verify:
            if path.read_bytes() != data:
                raise ValueError("terrain result mismatch " + path.name)
        else:
            seal(path, data)

    train_spec, _, train_id = dataset.catalog(cache, "fit")
    dev = inputs(source, cache, "dev")
    models = {k: p.Model.load(folder / k) for k in p.ARCH}
    for k, m in models.items():
        if (
            m.kind != k
            or m.meta["fit"] != train_id
            or m.meta["dev"] != dev.identity
            or m.meta["context"] != dataset.context(train_spec)
            or dataset.context(dev.spec) != dataset.context(train_spec)
        ):
            raise ValueError("terrain model selection manifest")
    tuned = analytic.fit(dev)
    parts = {}
    for part in PARTS:
        d = inputs(source, cache, part)
        report = {}
        rows = {}
        masks = {}
        for k, raised, height in compare(models, d, tuned["rule"]):
            report[k], rows[k] = metrics.score(
                d.height, d.fused[:, 1] > 0, raised, height
            )
            masks[k] = np.packbits(raised, axis=-1)
        paired = metrics.paired(rows)
        data = blocks.encode({**masks, **{"metrics_" + k: v for k, v in rows.items()}})
        publish(out / (part + ".npz"), data)
        parts[part] = dict(
            cache=d.identity,
            archive=digest(data),
            n=len(d.height),
            unknown_fused=int((~d.observed).sum()),
            unknown_single=int((~(d.single[:, 1] > 0).any((1, 2))).sum()),
            arms=report,
            differences=paired,
        )
        if progress:
            progress(
                str(
                    (
                        part,
                        {
                            k: round(v["iou"]["value"] or 0.0, 4)
                            for k, v in report.items()
                        },
                    )
                )
            )
        del d
    info = dict(
        format="stationary-height-results-1",
        scope="synthetic",
        context=dataset.context(train_spec),
        fit=train_id,
        dev=dev.identity,
        models={k: m.identity for k, m in models.items()},
        numpy=np.__version__,
        opencv=cv2.__version__,
        geometry=tuned,
        code={
            x.name: digest(x.read_bytes())
            for x in [Path(__file__), Path(analytic.__file__), Path(metrics.__file__)]
        },
        parts=parts,
    )
    summary = canonical(info) + b"\n"
    publish(out / "results.json", summary)
    return digest(summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "cache", "folder", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    print(evaluate(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
