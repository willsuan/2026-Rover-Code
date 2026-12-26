"""Compare two independent path priors against a newly drawn physical reserve."""

from __future__ import annotations
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
from rover_replay.records import canonical, digest, parse
from .. import corpus
from ..missing_rates import cases
from . import draw, measure, trial

PANELS = (*draw.PARTS, "wrong_view", "masked", "blank")


def selection():
    base = Path(__file__).parent
    names = (
        "study.py",
        "draw.py",
        "trial.py",
        "geometry.py",
        "measure.py",
        "../assessment.py",
        "../cache.py",
        "../portable.py",
        "../observe.py",
        "../efficient/inputs.py",
        "../efficient/features.cpp",
        "../efficient/decision.py",
        "../association/detector.py",
        "../association/motion.py",
        "../association/features.py",
        "../missing_rates/replay.py",
        "../missing_rates/response.py",
        "../missing_rates/cases.py",
        "../../contact_study/screen.py",
        "../../terrain_forecast/decisions.py",
    )
    return dict(
        version="geometry-comparison-1",
        seed=draw.SEED,
        frozen=trial.LOCKS,
        code={name: digest((base / name).read_bytes()) for name in names},
    )


def partition(panel):
    if panel not in PANELS:
        raise ValueError("unregistered test")
    return (panel, "clean") if panel in draw.PARTS else ("test", panel)


def collect(root, panel, source, engine, *, pilot=False):
    part, fault = partition(panel)
    entries = draw.catalog(root, part, source, pilot=pilot)
    observations = {}
    timings = {}
    # Finish all wheel-free forecasts and geometry before exposing the first
    # encoder sample. Physical outcomes are read only after both arms finish.
    for sensor in ("blind", "full"):
        wheels = sensor == "full"
        keys = tuple(k for k in corpus.OBS if k != "encoder" or wheels)
        rows = []
        start = perf_counter()
        for e in entries:
            data = trial.visual(corpus.read(root, part, e, keys=keys), fault)
            for i in range(e["count"]):
                row = engine.inspect({k: v[i] for k, v in data.items()}, wheels=wheels)
                rows.append(row)
        timings[sensor] = perf_counter() - start
        observations[sensor] = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    labels = [
        cases.outcomes(
            corpus.read(
                root,
                part,
                e,
                keys=("path", "gyro", "encoder", "tilt", "slip", "first_ms"),
            )
        )
        for e in entries
    ]
    data = measure.Bundle(
        np.concatenate([v["actual"] for v in labels]),
        np.concatenate([v["hit"] for v in labels]),
        observations,
    )
    return data.check(), timings


def calibrate(body, data, source, *, pilot):
    level = measure.validate(data.calibrate(), len(data.hit))
    return canonical(
        dict(
            version="swept-ground-1",
            selection=body,
            source=source,
            level=level,
            starts=len(data.hit),
            pilot=pilot,
        )
    )


def read(path, expected, body, source, *, pilot):
    raw = path.read_bytes()
    doc = parse(raw)
    if (
        digest(raw) != expected
        or canonical(doc) != raw
        or doc["version"] != "swept-ground-1"
        or doc["selection"] != body
        or doc["source"] == source
        or doc["pilot"] is not pilot
        or doc["starts"] != (32 if pilot else draw.PARTS["calibration"])
    ):
        raise ValueError("wrong calibration conditions")
    return measure.validate(doc["level"], doc["starts"])


def run(root, paths, out, panel, source, *, thresholds=None, verify=False, pilot=False):
    if (thresholds is None) != (panel == "calibration"):
        raise ValueError("calibrate separately before testing")
    tag = selection()
    dst = out / panel
    if thresholds is not None:
        table = read(
            out / "calibration/thresholds.json", thresholds, tag, source, pilot=pilot
        )
    engine = trial.Evaluator.load(paths)
    data, timing = collect(root, panel, source, engine, pilot=pilot)
    start = perf_counter()
    if panel == "calibration":
        doc = calibrate(tag, data, source, pilot=pilot)
        corpus.write_once(dst / "thresholds.json", doc, verify)
        thresholds = digest(doc)
        table = parse(doc)["level"]
        print("thresholds", thresholds, flush=True)
    draws = 64 if pilot else measure.DRAWS
    report, decisions = measure.measure(data, table, engine.fixed, draws=draws)
    timing["evaluation"] = perf_counter() - start
    rows = {
        f"{name}.{k}": v
        for name, values in data.tape.items()
        for k, v in values.items()
    }
    arrays = dict(
        traces=rows, actions=decisions, outcomes=dict(actual=data.actual, hit=data.hit)
    )
    files = {}
    for name, values in arrays.items():
        blob = corpus.encode(values)
        corpus.write_once(dst / (name + ".npz"), blob, verify)
        files[name] = digest(blob)
    doc = canonical(
        dict(
            version="swept-results-1",
            panel=panel,
            pilot=pilot,
            source=source,
            selection=digest(canonical(tag)),
            old=engine.fixed,
            thresholds=thresholds,
            files=files,
            groups=len(data.hit),
            resampling=dict(seed=measure.SEED, draws=draws),
            analysis=report,
        )
    )
    corpus.write_once(dst / "summary.json", doc, verify)
    return digest(doc), timing


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("draw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("panel", choices=PANELS)
    p.add_argument("--source", required=True)
    for key in trial.Inputs.__annotations__:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--thresholds")
    p.add_argument("--timing", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    paths = trial.Inputs(
        **{key: getattr(a, key) for key in trial.Inputs.__annotations__}
    )
    sha, times = run(
        a.draw,
        paths,
        a.out,
        a.panel,
        a.source,
        thresholds=a.thresholds,
        verify=a.verify,
        pilot=a.pilot,
    )
    print("summary", a.panel, sha, flush=True)
    if a.timing:
        if a.verify:
            p.error("record timings on the first pass")
        corpus.write_once(a.timing, canonical(times), False)


if __name__ == "__main__":
    main()
