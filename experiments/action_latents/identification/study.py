"""Reconcile the original screen before comparing correction by calibration."""

from __future__ import annotations
import argparse
from io import BytesIO
from pathlib import Path
from time import perf_counter
import numpy as np
from rover_replay.records import canonical, digest
from .. import corpus, portable, assessment
from ..missing_rates import replay, study as rates, score as rate_score
from . import design, record, predict, dataset, memory, measure

TEST = {
    "test": ("test", "same"),
    "geometry": ("geometry", "same"),
    "lag_grip": ("lag_grip", "same"),
    "substitute": ("test", "substitute"),
    "old": ("lag_grip", "old"),
}
PANELS = {"dev": ("dev", "same"), "calibration": ("calibration", "same"), **TEST}


def code():
    return {
        p: digest((Path(__file__).parent / p).read_bytes())
        for p in (
            "measure.py",
            "study.py",
            "../assessment.py",
            "../augmentation/contrast.py",
            "../missing_rates/study.py",
            "../missing_rates/score.py",
            "../missing_rates/replay.py",
        )
    }


def identity(fit, summary):
    return dict(
        version="memory-selection-1",
        fit=fit,
        rates=design.RATE_SELECTION,
        development=summary,
        code=code(),
        methods=list(measure.NAMES),
    )


def parent(lock, video, fit):
    original = rates.release(design.FIT, design.RATE_SELECTION, video)
    sel = rates.read(rates.LOCKS / "memory.json", lock)
    if sel != identity(fit, sel["development"]):
        raise ValueError("changed memory choice")
    return digest(canonical(dict(rates=original, memory=lock))), original


def verified_arrays(folder, meta, file, keys):
    blob = (folder / file).read_bytes()
    if len(blob) > 60_000_000 or digest(blob) != meta["files"][file]:
        raise ValueError("rate trace mismatch")
    with np.load(BytesIO(blob), allow_pickle=False) as values:
        if len(values.files) != len(set(values.files)) or not set(keys) <= set(
            values.files
        ):
            raise ValueError("invalid recorded fields")
        return {k: values[k] for k in keys}


def reconcile(data, traces, expected, original, levels, cutoff):
    # The locked reader is only a control. Its arrays are opened after the
    # corrected forecasts and their inputs have been frozen.
    meta = rates.read(traces / "summary.json", expected)
    if (
        meta["version"] != "rate-results-1"
        or meta["fit"] != design.FIT
        or meta["primary"] != portable.PRIMARY
        or meta["locked"] != original
        or meta["thresholds"] != cutoff
        or meta["source"] != data.source
        or meta["panel"] != data.part
    ):
        raise ValueError("wrong original replay")
    if data.part == "dev":
        choice = rates.read(rates.LOCKS / "rates.json", design.RATE_SELECTION)
        if expected != choice["development"] or choice != rates.selection(
            design.FIT, expected
        ):
            raise ValueError("development mismatch")
    raw = verified_arrays(
        traces,
        meta,
        "traces.npz",
        (
            "actual",
            "hit",
            "mixture.support",
            "mixture.states",
            "mixture.scores",
            "measured.states",
            "measured.scores",
        ),
    )
    if any(
        not np.array_equal(raw[k], v)
        for k, v in (
            ("actual", data.actual),
            ("hit", data.hit),
            ("mixture.support", data.guards["support"]),
        )
    ):
        raise ValueError("outcome or support mismatch")
    # Backend roundoff is diagnostic only. Every original mask and selected
    # index must still agree exactly, including holds.
    eps = dict(
        position=float(np.max(abs(raw["mixture.states"] - data.base))),
        probability=float(np.max(abs(raw["mixture.scores"] - data.guards["risk"]))),
    )
    if eps["position"] > 5e-5 or eps["probability"] > 2e-4:
        raise ValueError("changed original forecast")
    key = "support" if levels is None else "admitted"
    control = verified_arrays(
        traces,
        meta,
        "actions.npz",
        ("measured." + key, "mixture." + key, "mixture.selected", "measured.selected"),
    )
    g = data.guards
    decision = (
        g["support"]
        if levels is None
        else replay.compose(
            "mixture",
            data.forecast(),
            g["strip"],
            g["support"],
            g["rigid"],
            rate_score.validate(levels),
        )["admitted"]
    )
    if not np.array_equal(decision, control["mixture." + key]):
        raise ValueError("original veto changed")
    measured = assessment.Forecast(
        raw["measured.states"], raw["measured.scores"]
    ).check(len(data))
    summary, trace = assessment.choices(
        measured.ranks()["endpoint"], control["measured." + key], data.actual, data.hit
    )
    if not np.array_equal(trace["selected"], control["measured.selected"]):
        raise ValueError("measured reference changed")
    review = dict(
        agreement=eps,
        accuracy=assessment.accuracy(measured, data.actual, data.hit),
        choices=summary,
    )
    return review, decision, control["mixture.selected"]


def execute(params, *, verify):
    panel = params.panel
    part, fault = PANELS[panel]
    hold = panel in TEST
    if (params.thresholds is not None) != hold:
        raise ValueError("wrong experiment stage")
    if part == "dev":
        if any((params.video, params.lock, params.rates_cut)):
            raise ValueError("unexpected dev options")
        locked = original = levels = None
    else:
        locked, original = parent(params.lock, params.video, params.fit)
        levels = rates.cutoffs(
            params.control / "calibration/thresholds.json", params.rates_cut, original
        )
    if hold:
        doc = rates.read(params.out / "calibration/thresholds.json", params.thresholds)
        if (
            doc["version"] != "memory-calibration-1"
            or doc["locked"] != locked
            or doc["rates_cut"] != params.rates_cut
            or set(doc["radii"]) != set(measure.NAMES)
        ):
            raise ValueError("wrong radius table")
        radii = doc["radii"]
    else:
        radii = None
    models, info = predict.read(params.models, params.fit)
    engine = replay.System.load(
        params.prior,
        design.FIT,
        params.original,
        reference=params.reference,
        accelerated=True,
    )
    tic = perf_counter()
    d = dataset.join(
        params.root, params.pads, engine, part, params.history, fault=fault
    )
    if part == "dev" and (
        info["sources"][part] != d.source or info["pads"][part] != d.calibration
    ):
        raise ValueError("different development sample")
    times = dict(preparation=perf_counter() - tic)
    tic = perf_counter()
    y = predict.panel(d, models)
    times["prediction"] = perf_counter() - tic
    forecasts = {
        "original": d.forecast(),
        **{k: d.forecast(y[:, i]) for i, k in enumerate(memory.NAMES)},
    }
    measured, admit, selected = reconcile(
        d, params.control / part, params.summary, original, levels, params.rates_cut
    )
    folder = params.out / panel
    cutoff = params.thresholds
    if part == "calibration":
        radii = measure.calibration(d, forecasts)
        table = canonical(
            dict(
                version="memory-calibration-1",
                locked=locked,
                source=d.source,
                rates_cut=params.rates_cut,
                radii=radii,
            )
        )
        cutoff = digest(table)
        corpus.write_once(folder / "thresholds.json", table, verify)
    metrics, choices, scores = measure.report(d, forecasts, admit, radii)
    if not np.array_equal(selected, choices["original"]):
        raise ValueError("original ranking changed")
    population = "test" if fault == "old" else part
    linked = corpus.catalog(params.root / "source", population)[2]
    physical = record.load(params.pads, population, linked, d.calibration).audit()
    trials = dataset.assignments(len(d), part, fault)
    audit = measure.mechanical(physical["metrics"][trials])
    files = {}
    for name, arrays in (
        ("forecasts", dict(original=d.base, states=y, probability=d.guards["risk"])),
        ("actions", dict(**choices, admitted=admit)),
        ("scores", dict(**scores, moving=d.moving)),
    ):
        data = corpus.encode(arrays)
        corpus.write_once(folder / (name + ".npz"), data, verify)
        files[name + ".npz"] = digest(data)
    result = canonical(
        dict(
            version="memory-results-1",
            fit=params.fit,
            locked=locked,
            source=d.source,
            part=part,
            panel=panel,
            fault=fault,
            history=d.calibration,
            cutoff=cutoff,
            original=params.summary,
            rates_cut=params.rates_cut,
            analysis=metrics,
            reference=measured,
            physical=audit,
            files=files,
        )
    )
    corpus.write_once(folder / "summary.json", result, verify)
    print("summary", panel, digest(result), flush=True)
    if part == "dev":
        lock = canonical(identity(params.fit, digest(result)))
        corpus.write_once(folder / "memory.json", lock, verify)
        print("selection", digest(lock), flush=True)
    return times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "root",
        "original",
        "prior",
        "reference",
        "pads",
        "models",
        "control",
        "out",
    ):
        p.add_argument(key, type=Path)
    p.add_argument("panel", choices=PANELS)
    for key in ("fit", "history", "summary"):
        p.add_argument("--" + key, required=True)
    for key in ("video", "lock", "rates-cut", "thresholds"):
        p.add_argument("--" + key)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--timing", type=Path)
    args = p.parse_args()
    times = execute(args, verify=args.verify)
    if args.timing:
        corpus.write_once(args.timing, canonical(times), False)


if __name__ == "__main__":
    main()
