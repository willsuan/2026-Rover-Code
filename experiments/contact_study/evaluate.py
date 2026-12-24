"""Compare admitted action sets on matched scenes, including missing-image controls."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, seal
from . import calibration, dataset, metrics, predict, screen

EVAL = ("test", "lag_grip", "geometry", "masked", "blank", "substitute")


def assess(d, values, levels, *, samples=4000):
    support = d.supported
    labels = d.contact
    if sorted(values) != sorted(predict.METHODS) or sorted(levels) != sorted(
        map(str, screen.LEVELS)
    ):
        raise ValueError("contact evaluation inventory")
    panel = {}
    arrays = {
        "contact": labels,
        "support": support,
        "event": d.event,
        "endpoints": d.endpoints,
        "truth": d.truth,
    }
    for method, x in values.items():
        panel[method] = metrics.discrimination(x, labels)
        if method != "link":
            panel[method].update(metrics.probability(x, labels))
        arrays["scores_" + method] = x
    results = {}
    for level in levels:
        arms = {"open": np.ones_like(support), "supported": support}
        for name, scores in values.items():
            cutoff = screen.Threshold(**levels[level][name])
            if str(cutoff.percent) != level:
                raise ValueError("wrong operating point")
            arms[name] = cutoff.admitted(scores, support)
        reports = {}
        per_scene = {}
        for name, admitted in arms.items():
            report, columns, choice = metrics.explain(
                d.endpoints, d.truth, labels, admitted
            )
            reports[name] = report
            per_scene[name] = columns
            arrays[f"index_{level}_{name}"] = choice.astype("i1")
            arrays[f"retained_{level}_{name}"] = admitted
        results[level] = dict(
            arms=reports, paired=metrics.differences(per_scene, labels, samples=samples)
        )
    return dict(
        n=len(labels),
        event_scenes=int(labels.any(1).sum()),
        events=int(labels.sum()),
        only_event_options=int(labels.all(1).sum()),
        unsupported=int((~support).sum()),
        no_frame=int((~d.observed).sum()),
        prediction=panel,
        levels=results,
    ), arrays


def check_sensor_control(test, variant, part):
    if (
        not np.array_equal(test["event"], variant["event"])
        or not np.array_equal(test["truth"], variant["truth"])
        or not np.array_equal(test["scores_blind"], variant["scores_blind"])
    ):
        raise ValueError("camera intervention changed the blind prediction or targets")
    if part == "blank" and variant["support"].any():
        raise ValueError("missing observation was treated as supported")


def paired_requests(source, cache, context):
    """Verify physical pairing and raw label correspondence before scoring."""
    reference = None
    for part in ("test", "lag_grip", "geometry"):
        info, entries, raw = dataset.corpus.catalog(source, part)
        points, _, _ = dataset.inventory(cache, part)
        if (
            raw != points["source"]
            or dataset.identity(points) != context
            or points["groups"] != info["groups"]
            or context["seed"] != info["seed"]
        ):
            raise ValueError("source and contact observations disagree")
        captures = [dataset.corpus.load(source / part, e, part) for e in entries]
        sample = {
            k: np.concatenate([a[k] for a in captures])
            for k in ("past", "plans", "path", "touch")
        }
        signals = np.concatenate(
            [
                sample["past"].reshape(len(sample["past"]), -1),
                sample["plans"].reshape(len(sample["past"]), -1),
            ],
            axis=1,
        )
        if part == "test":
            reference = signals
        if not np.array_equal(reference[: len(signals)], signals):
            raise ValueError("unpaired requests")
        touch = sample["touch"]
        event = np.where(touch.any(axis=-1), touch.argmax(axis=-1), 20)
        yield part, (event, sample["path"][:, :, -1].copy(), raw)


def run(source, cache, folder, cutoffs, out, *, verify=False, progress=None):
    def publish(path, value):
        if verify:
            if path.read_bytes() != value:
                raise ValueError("contact result mismatch " + path.name)
        else:
            seal(path, value)

    ctx, models, levels, receipt = calibration.checked(cache, folder, cutoffs)
    targets = dict(paired_requests(source, cache, ctx))
    runs = {}
    test = None
    for part in EVAL:
        d, signature, info = calibration.load_split(cache, part, ctx)
        expected, truth, source_id = targets[dataset.origin(part)]
        if not (
            np.array_equal(d.event, expected)
            and np.array_equal(d.truth, truth)
            and source_id == info["source"]
        ):
            raise ValueError("labels or scene order changed")
        estimates = predict.score_models(models, d.scores, d.timeline)
        report, arrays = assess(d, estimates, levels)
        if part == "test":
            test = arrays
        if part in ("masked", "blank", "substitute"):
            check_sensor_control(test, arrays, part)
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        blob = buf.getvalue()
        publish(out / (part + ".npz"), blob)
        runs[part] = dict(source=signature, archive=digest(blob), **report)
        if progress:
            progress(
                f"{part} {report['n']} scenes {report['event_scenes']} with contacts"
            )
        del d
    meta = dict(
        format="contact-evaluation-1",
        scope="synthetic",
        calibration=receipt,
        levels=levels,
        parts=runs,
        code={
            p.name: digest(p.read_bytes())
            for p in (Path(__file__), Path(metrics.__file__))
        },
    )
    final = canonical(meta) + b"\n"
    publish(out / "results.json", final)
    return digest(final)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "cache", "folder", "cutoffs", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    print(
        run(
            a.source,
            a.cache,
            a.folder,
            a.cutoffs,
            a.out,
            verify=a.verify,
            progress=lambda x: print(x, flush=True),
        )
    )


if __name__ == "__main__":
    main()
