"""Replay a fixed sensor budget from the registered simulation and save the evidence."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from rover_replay.records import canonical, digest, parse
from .. import corpus, portable
from . import replay, cases, score

LOCKS = Path(__file__).resolve().parents[1] / "locks"


def code():
    names = (
        "cases.py",
        "replay.py",
        "score.py",
        "study.py",
        "../assessment.py",
        "../cache.py",
        "../portable.py",
        "../observe.py",
        "../efficient/inputs.py",
        "../efficient/features.cpp",
        "../augmentation/contrast.py",
        "../../contact_study/screen.py",
        "../../terrain_forecast/decisions.py",
    )
    return {k: digest((Path(__file__).parent / k).read_bytes()) for k in names}


def selection(fit, development):
    return dict(
        version="rate-selection-1",
        primary=portable.PRIMARY,
        fit=fit,
        development=development,
        methods=list(replay.METHODS),
        code=code(),
    )


def read(path, signature):
    data = path.read_bytes()
    doc = parse(data)
    if digest(data) != signature or canonical(doc) != data:
        raise ValueError("changed experiment record")
    return doc


def release(fit, lock, video):
    # Import the training-side identities only after the rate arm is locked.
    from .. import evaluation

    saved = read(LOCKS / "rates.json", lock)
    if saved != selection(fit, saved["development"]):
        raise ValueError("unexpected rate development record")
    chosen = evaluation.Selection.read(LOCKS, portable.PRIMARY, video)
    return digest(canonical(dict(original=chosen.digest, rates=lock)))


def save(folder, dataset, meta, verify, levels=None):
    results, decisions, rows = score.measure(dataset, levels)
    arrays = {k + "." + f: t for k, d in dataset.tape.items() for f, t in d.items()}
    arrays.update(actual=dataset.actual, hit=dataset.hit, measured=dataset.measured)
    blocks = {"traces.npz": arrays, "actions.npz": decisions, "rows.npz": rows}
    files = {}
    for name, values in blocks.items():
        blob = corpus.encode(values)
        corpus.write_once(folder / name, blob, verify)
        files[name] = digest(blob)
    doc = canonical(
        dict(
            version="rate-results-1",
            source=dataset.source,
            panel=dataset.panel,
            files=files,
            analysis=results,
            **meta,
        )
    )
    corpus.write_once(folder / "summary.json", doc, verify)
    return digest(doc)


def cutoffs(path, signature, key):
    doc = read(path, signature)
    if (
        doc["version"] != "rate-calibration-1"
        or doc["locked"] != key
        or doc["groups"] != corpus.COUNTS["calibration"]
    ):
        raise ValueError("wrong rate calibration")
    return score.validate(doc["thresholds"])


def run(
    root,
    models,
    reference,
    weights,
    fit,
    out,
    panel,
    *,
    video=None,
    lock=None,
    thresholds=None,
    verify=False,
):
    if panel not in cases.PANELS or (thresholds is not None) != (panel in cases.TEST):
        raise ValueError("wrong stage or missing thresholds")
    if panel == "dev":
        if lock is not None or video is not None:
            raise ValueError("development takes no selection")
        identity = None
    else:
        identity = release(fit, lock, video)
    levels = (
        None
        if panel not in cases.TEST
        else cutoffs(out / "calibration/thresholds.json", thresholds, identity)
    )
    system = replay.System.load(
        weights, fit, models, reference=reference, accelerated=True
    )
    tic = perf_counter()
    data, cost = cases.collect(root, system, panel)
    elapsed = perf_counter() - tic
    dest = out / panel
    info = dict(
        primary=portable.PRIMARY, fit=fit, locked=identity, thresholds=thresholds
    )
    if panel == "calibration":
        levels = score.validate(score.calibrate(data))
        body = canonical(
            dict(
                version="rate-calibration-1",
                locked=identity,
                groups=len(data),
                source=data.source,
                thresholds=levels,
            )
        )
        info["thresholds"] = digest(body)
        corpus.write_once(dest / "thresholds.json", body, verify)
    summary = save(dest, data, info, verify, levels)
    if panel == "dev":
        body = canonical(selection(fit, summary))
        corpus.write_once(dest / "rates.json", body, verify)
        print("selection", digest(body), flush=True)
    print("summary", panel, summary, flush=True)
    return dict(panel=panel, run_seconds=elapsed, inference_ms=cost)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "models", "reference", "weights", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("panel", choices=cases.PANELS)
    p.add_argument("--fit", required=True)
    p.add_argument("--video")
    p.add_argument("--lock")
    p.add_argument("--thresholds")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--timing", type=Path)
    args = p.parse_args()
    elapsed = run(
        args.root,
        args.models,
        args.reference,
        args.weights,
        args.fit,
        args.out,
        args.panel,
        video=args.video,
        lock=args.lock,
        thresholds=args.thresholds,
        verify=args.verify,
    )
    if args.timing:
        corpus.write_once(args.timing, canonical(elapsed), False)


if __name__ == "__main__":
    main()
