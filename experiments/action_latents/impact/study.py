"""Evaluate the unconditional mixture and record the original five goal decisions."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from rover_replay.records import canonical, digest, parse, seal
from .. import corpus, evaluation, fit, forecast, portable, screening
from ..augmentation import contrast
from . import data, distribution as dist, predictor, train

LOCKS = Path(__file__).resolve().parents[1] / "locks"
PANELS = ("test", "geometry", "lag_grip", "masked", "blank", "wrong_view", "gyro_bias")
BASE = ("ensemble", "paired")
PAIRS = (("split", "single"), ("split", "strips"), ("split", "untimed"))
EDGES = tuple(("split", k) for k in BASE)
ORDER = (*predictor.METHODS, *BASE)


def code():
    return {
        p: digest((Path(__file__).parent / p).read_bytes())
        for p in (
            "distribution.py",
            "study.py",
            "../augmentation/contrast.py",
            "../assessment.py",
            "../screening.py",
            "../../contact_study/screen.py",
        )
    }


def infer(dataset, systems):
    mixtures = {}
    diagnostics = {}
    for name, networks in systems.items():
        members = []
        record = {}
        for seed, model in zip(predictor.SEEDS, networks, strict=True):
            output = train.infer(model, dataset)
            model_dist = dist.member(output, name)
            if dataset.part == "dev":
                record[str(seed)] = dist.diagnostics(
                    model_dist,
                    dataset.results["physical"].numpy(),
                    dataset.results["first"].numpy(),
                )[0]
            members.append(model_dist)
        mixtures[name] = dist.average(members)
        if record:
            diagnostics[name] = record
    return mixtures, diagnostics


def cases(root, reference, systems, info, panel):
    if panel in ("dev", "calibration"):
        part, fault = panel, "clean"
    elif panel in PANELS:
        part, fault, _ = evaluation.PANELS[panel]
    else:
        raise ValueError("unsupported interaction panel")
    dataset, group = data.load(root, part, fault, keep=True)
    if (
        panel == "dev"
        and dataset.hashes != info["dev"]
        or panel != "dev"
        and dataset.hashes["source"] in (info["train"]["source"], info["dev"]["source"])
        or panel == "blank"
        and group.support.any()
    ):
        raise ValueError("wrong evaluation sources")
    pinned = forecast.lock(LOCKS / "primary.json", portable.PRIMARY)
    predictions, _, _ = forecast.run_models(
        group, reference, fit.ENSEMBLE, pinned=pinned
    )
    mix, diagnostics = infer(dataset, systems)
    first = dataset.results["first"].numpy()
    models = {k: d.forecast() for k, d in mix.items()}
    models.update(ensemble=predictions["ensemble"], paired=group.references()[0])
    return group, first, models, mix, diagnostics


def compare(statistics, edges, *, blocks=False):
    if blocks:
        # A donor may also be a recipient. Preserve complete camera shards.
        statistics = {
            k: {
                name: v.reshape(-1, corpus.SHARD).mean(-1)
                for name, v in metrics.items()
            }
            for k, metrics in statistics.items()
        }
    return contrast.paired(statistics, edges)


def verdict(pairs):
    forecast_gain = (
        pairs["split-single"]["location_nll"]["hi"] < 0
        and pairs["split-single"]["endpoint_m"]["hi"] < 0.001
    )
    return dict(
        forecast=forecast_gain,
        decisions=contrast.better(pairs["split-single"]),
        versus_ensemble=contrast.better(pairs["split-ensemble"]),
    )


def measure(group, first, models, mixtures, *, calibration=None, blocks=False):
    if (
        set(models) != set(ORDER)
        or set(mixtures) != set(predictor.METHODS)
        or not np.array_equal(first < 4, group.hit)
    ):
        raise ValueError("missing methods or incorrect outcomes")
    geometry = group.references()[1].probability
    report, actions, rows = contrast.endpoints(
        models, geometry, group.support, group.actual, group.hit, calibration
    )
    # Every comparison uses identical scene rows. The original references
    # make no claim to provide a distribution over event time.
    pairs = compare(rows, EDGES, blocks=blocks)
    evidence = dict(first=first)
    for k, m in mixtures.items():
        diagnostic, extra = dist.diagnostics(m, group.actual, first)
        report[k]["distribution"] = diagnostic
        rows[k].update(extra)
        evidence[k + ".event"] = m.events
    pairs.update(compare(rows, PAIRS, blocks=blocks))
    for name, values in rows.items():
        for label, v in values.items():
            evidence[name + "." + label] = v
    audit = dict(
        groups=len(first),
        models=report,
        paired=pairs,
        resampling="shard" if blocks else "start",
    )
    return audit, corpus.encode(actions), corpus.encode(evidence)


def commit(folder, group, estimates, records, metadata, verify):
    forecasts = forecast.package(group, estimates)
    files = {"forecasts.npz": forecasts, **records}
    doc = canonical(
        dict(
            source=group.data.hashes,
            files={k: digest(v) for k, v in files.items()},
            **metadata,
        )
    )
    for name, blob in files.items():
        corpus.write_once(folder / name, blob, verify)
    corpus.write_once(folder / "summary.json", doc, verify)
    return digest(doc)


def development(root, reference, folder, signature, out, verify):
    models, info = train.read(folder, signature)
    group, first, preds, mixtures, seeds = cases(root, reference, models, info, "dev")
    analysis, actions, metrics = measure(group, first, preds, mixtures)
    meta = dict(
        version="first-impact-dev-1",
        analysis=analysis,
        seeds=seeds,
        primary=portable.PRIMARY,
        model=signature,
        guard="support",
    )
    summary = commit(
        out, group, preds, {"actions.npz": actions, "rows.npz": metrics}, meta, verify
    )
    decision = canonical(
        dict(
            version="first-impact-selection-1",
            fit=signature,
            primary=portable.PRIMARY,
            development=summary,
            code=code(),
        )
    )
    corpus.write_once(out / "impact.json", decision, verify)
    return digest(decision)


def unlock(folder, signature, identity, video):
    primary = evaluation.Selection.read(LOCKS, portable.PRIMARY, video)
    raw = (LOCKS / "impact.json").read_bytes()
    doc = parse(raw)
    if (
        digest(raw) != identity
        or canonical(doc) != raw
        or doc["code"] != code()
        or doc["version"] != "first-impact-selection-1"
        or doc["fit"] != signature
        or doc["primary"] != portable.PRIMARY
    ):
        raise ValueError("changed impact selection")
    chosen = digest(canonical(dict(navigation=primary.digest, impact=identity)))
    return chosen, *train.read(folder, signature)


def calibrate(root, reference, systems, info, selection, out, verify):
    group, _, preds, _, _ = cases(root, reference, systems, info, "calibration")
    table = screening.calibrate(
        preds, group.references()[1].probability, group.support, group.actual, group.hit
    )
    raw = forecast.package(group, preds)
    doc = canonical(
        dict(
            version="first-impact-calibration-1",
            selection=selection,
            source=group.data.hashes,
            forecasts=digest(raw),
            thresholds=table,
        )
    )
    corpus.write_once(out / "forecasts.npz", raw, verify)
    corpus.write_once(out / "thresholds.json", doc, verify)
    return digest(doc)


def checked(path, cut, selection):
    raw = path.read_bytes()
    doc = parse(raw)
    if (
        digest(raw) != cut
        or canonical(doc) != raw
        or doc["version"] != "first-impact-calibration-1"
        or doc["selection"] != selection
        or set(doc["thresholds"]["models"]) != set(ORDER)
    ):
        raise ValueError("different impact calibration")
    return doc


def evaluate(
    root, reference, systems, info, selection, out, name, cutoffs, identity, verify
):
    if name not in PANELS or cutoffs["selection"] != selection:
        raise ValueError("wrong evaluation request")
    g, first, preds, mix, _ = cases(root, reference, systems, info, name)
    if g.data.hashes["source"] == cutoffs["source"]["source"]:
        raise ValueError("reused calibration history")
    report, actions, rows = measure(
        g,
        first,
        preds,
        mix,
        calibration=cutoffs["thresholds"],
        blocks=name == "wrong_view",
    )
    if name == "test":
        report["primary"] = verdict(report["paired"])
    meta = dict(
        version="first-impact-test-1",
        name=name,
        selection=selection,
        thresholds=identity,
        analysis=report,
    )
    return commit(
        out, g, preds, {"actions.npz": actions, "rows.npz": rows}, meta, verify
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "reference", "fitted", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("stage", choices=("dev", "calibration", "test"))
    p.add_argument("--fit", required=True)
    p.add_argument("--selection")
    p.add_argument("--video")
    p.add_argument("--cutoffs")
    p.add_argument("--timing", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    fit.configure("cpu")
    times = {}
    start = perf_counter()
    folder = args.out / "calibration"
    if args.stage == "dev":
        signature = development(
            args.root,
            args.reference,
            args.fitted,
            args.fit,
            args.out / "dev",
            args.verify,
        )
        times["dev"] = perf_counter() - start
        print("dev", signature, flush=True)
    else:
        if not args.selection or not args.video:
            p.error("need both impact and video decisions")
        selection, models, info = unlock(
            args.fitted, args.fit, args.selection, args.video
        )
        params = (args.root, args.reference, models, info, selection)
        if args.stage == "calibration":
            key = calibrate(*params, folder, args.verify)
            times["calibration"] = perf_counter() - start
            print("calibration", key, flush=True)
        else:
            if not args.cutoffs:
                p.error("separate calibration required")
            levels = checked(folder / "thresholds.json", args.cutoffs, selection)
            for panel in PANELS:
                start = perf_counter()
                key = evaluate(
                    *params, args.out / panel, panel, levels, args.cutoffs, args.verify
                )
                times[panel] = perf_counter() - start
                print(panel, key, flush=True)
    if args.timing:
        seal(args.timing, canonical(times))


if __name__ == "__main__":
    main()
