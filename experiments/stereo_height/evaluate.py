"""Pair raw captures, measured returns, selected contours and terrain labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from hazard_map import analytic, blocks, dataset, metrics, predict
from rover_replay.records import canonical, digest, seal
from single_survey import select as prior

from . import cache, capture, contrast, select


def read(source, images, part, pilot):
    s = capture.recipe(part, pilot)
    entries, key = blocks.inventory(source / part, s)
    d = cache.read(images, part, pilot=pilot)
    if cache.recipe(s, key) != d.spec:
        raise ValueError("unpaired stereo images")
    for e in entries:
        ix = slice(e["first"], e["first"] + e["count"])
        raw = blocks.load(source / part / e["name"], e, capture.check)
        if not np.array_equal(raw["height"], d.height[ix]):
            raise ValueError("different stereo labels")
    return d


def infer(m, d, *, frozen=False):
    if not frozen and m.net.meta["context"] != dataset.context(d.spec):
        raise ValueError("stereo test context")
    pred = []
    for i in range(0, len(d.height), 8):
        ix = slice(i, i + 8)
        if frozen:
            z = m.batch(d.features[ix], d.observed[ix])
        else:
            z = m.batch(d.features[ix], d.agreement[ix], d.observed[ix])
        pred.append(z)
    return tuple(
        np.concatenate([getattr(z, k) for z in pred]) for k in ("raised", "height")
    )


def compare(models, rule, reference, d):
    yield "single", analytic.original(d.single), d.single[:, 0].clip(0.0, 0.2)
    yield "tuned", *analytic.apply(d.features, rule)
    yield "frozen", *infer(reference, d, frozen=True)
    for name, m in models.items():
        yield name, *infer(m, d)


def support(d):
    """Report both any measured hit and the stronger route support threshold."""
    positive = d.height >= predict.LIMIT
    visible = d.single[:, 1]
    return dict(
        no_plane=int((~d.observed).sum()),
        cells_measured=metrics.ratio((visible > 0).sum(), visible.size),
        cells_route=metrics.ratio((visible >= 0.30).sum(), visible.size),
        positives_unmeasured=metrics.ratio(
            ((visible == 0) & positive).sum(), positive.sum()
        ),
        positives_off_route_support=metrics.ratio(
            ((visible < 0.30) & positive).sum(), positive.sum()
        ),
        positive_cells_lost_plane=metrics.ratio(
            positive[~d.observed].sum(), positive.sum()
        ),
    )


def score(d, rows, baseline=None):
    scores, counts, masks = {}, {}, {}
    for k, raised, height in rows:
        if raised[~d.observed].any() or height[~d.observed].any():
            raise ValueError("prediction without plane")
        scores[k], counts[k] = metrics.score(
            d.height, d.single[:, 1] > 0, raised, height
        )
        masks[k] = np.packbits(raised, axis=-1)
    blob = blocks.encode({**masks, **{"metrics_" + k: v for k, v in counts.items()}})
    stat = dict(
        capture=d.spec["source"],
        measurement=d.identity,
        n=len(d.height),
        support=support(d),
        scores=scores,
        differences=contrast.paired(counts, baseline=baseline),
        archive=digest(blob),
    )
    return counts, stat, blob


def evaluate(
    source, images, folder, previous, out, *, pilot=False, verify=False, progress=None
):
    def publish(path, raw):
        if verify:
            if path.read_bytes() != raw:
                raise ValueError("different stereo results " + path.name)
        else:
            seal(path, raw)

    selection, models, key = select.load(folder, pilot)
    for part in ("fit", "dev"):
        if selection[part] != cache.catalog(images, part, pilot)[2]:
            raise ValueError("unrelated development selection")
    old, refs, old_key = prior.load(previous, pilot)
    reference = refs[old["selected"]]
    parts = {}
    base_labels = base_counts = None
    for part in capture.EVAL:
        d = read(source, images, part, pilot)
        repeat = part in ("unshaded", "blank")
        if repeat and not np.array_equal(base_labels[: len(d.height)], d.height):
            raise ValueError("mismatched repeat geometry")
        rows = compare(models, selection["geometry"]["rule"], reference, d)
        counts, stat, blob = score(d, rows, base_counts if repeat else None)
        if part == "test":
            base_labels = d.height
            base_counts = counts
        if part == "blank" and d.observed.any():
            raise ValueError("support on a blank pair")
        parts[part] = stat
        publish(out / (part + ".npz"), blob)
        if progress:
            progress(
                str(
                    (
                        part,
                        {
                            k: round(v["iou"]["value"] or 0, 5)
                            for k, v in stat["scores"].items()
                        },
                        stat["support"]["no_plane"],
                    )
                )
            )
        del d, rows

    doc = dict(
        format="stereo-height-results-1",
        scope="synthetic",
        pilot=pilot,
        selection=key,
        prior=old_key,
        frozen=reference.identity,
        parts=parts,
        numpy=np.__version__,
        opencv=cv2.__version__,
        code={
            p.name: digest(p.read_bytes())
            for p in (
                Path(__file__),
                Path(metrics.__file__),
                Path(contrast.__file__),
                Path(select.__file__),
            )
        },
    )
    raw = canonical(doc) + b"\n"
    publish(out / "results.json", raw)
    return digest(raw)


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "images", "folder", "previous", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--verify", action="store_true")
    print(evaluate(**vars(p.parse_args()), progress=lambda x: print(x, flush=True)))


if __name__ == "__main__":
    main()
