"""Replay the complete frozen experiment, keeping observations separate from truth."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from rover_replay.records import canonical, digest, parse
from . import corpus, fit, forecast, screening, study

PANELS = {
    "test": ("test", "clean", "fp32"),
    "geometry": ("geometry", "clean", "fp32"),
    "lag_grip": ("lag_grip", "clean", "fp32"),
    "masked": ("test", "masked", None),
    "blank": ("test", "blank", None),
    "wrong_view": ("test", "wrong_view", "fp32"),
    "gyro_bias": ("test", "gyro_bias", "fp32"),
    "no_wheels": ("test", "no_wheels", None),
    "geometry_no_wheels": ("geometry", "no_wheels", None),
    "lag_grip_no_wheels": ("lag_grip", "no_wheels", None),
    "bf16": ("test", "clean", "bf16"),
    "geometry_bf16": ("geometry", "clean", "bf16"),
    "lag_grip_bf16": ("lag_grip", "clean", "bf16"),
}


@dataclass(frozen=True)
class Selection:
    identities: dict
    digest: str

    @classmethod
    def read(cls, folder, primary, video):
        ids = {}
        for name, key in (("primary", primary), ("video", video)):
            part = forecast.lock(folder / (name + ".json"), key)
            expected = {k for group in study.SUITES[name] for k in study.GROUPS[group]}
            if set(part) != expected:
                raise ValueError("incomplete comparison")
            ids.update(part)
        return cls(ids, digest(canonical(dict(primary=primary, video=video))))


def source_identity(root, part):
    cfg, _, h = corpus.catalog(root / "source", part)
    if cfg != corpus.recipe(part, corpus.COUNTS[part]):
        raise ValueError("wrong simulation size or generator")
    return h


def infer(root, folder, selected, part, fault, video):
    source = source_identity(root, part)
    if fault == "no_wheels":
        names = study.GROUPS["blind"]
    elif video == "bf16":
        names = study.GROUPS["video"]
    elif video == "fp32":
        names = study.CORE + study.GROUPS["video"]
    else:
        names = study.CORE
    p = forecast.panel(root, part, fault, video)
    if len(p.data) != corpus.COUNTS[part] or p.data.hashes["source"] != source:
        raise ValueError("mismatched panel")
    models, _, latent = forecast.run_models(
        p,
        folder,
        names,
        pinned=selected.identities,
        diagnostics=part == "test"
        and fault in ("clean", "no_wheels")
        and video != "bf16",
    )
    previous, geometry = p.references()
    if fault != "no_wheels":
        models["paired"] = previous
    return p, models, geometry.probability, latent


def calibrate(root, folder, selected, out, *, verify=False):
    calibrations = {}
    source = None
    for fault, video in (("clean", "fp32"), ("no_wheels", None)):
        p, models, geometry, _ = infer(
            root, folder, selected, "calibration", fault, video
        )
        signature = p.data.hashes["source"]
        if source is not None and source != signature:
            raise ValueError("calibration inputs refer to different starts")
        source = signature
        table = screening.calibrate(models, geometry, p.support, p.actual, p.hit)
        raw = forecast.package(p, models)
        corpus.write_once(out / (fault + ".npz"), raw, verify)
        calibrations[fault] = dict(
            source=p.data.hashes, thresholds=table, forecasts=digest(raw)
        )
        del p, models, geometry
    raw = canonical(
        dict(
            version="action-calibration-1",
            selection=selected.digest,
            calibration=calibrations,
        )
    )
    corpus.write_once(out / "thresholds.json", raw, verify)
    return digest(raw)


def thresholds(path, selected, expected):
    blob = path.read_bytes()
    values = parse(blob)
    if (
        digest(blob) != expected
        or canonical(values) != blob
        or values["version"] != "action-calibration-1"
        or values["selection"] != selected.digest
        or set(values["calibration"]) != {"clean", "no_wheels"}
    ):
        raise ValueError("invalid calibration")
    return values["calibration"]


def assess(root, folder, selected, table, identity, out, name, *, verify=False):
    part, fault, video = PANELS[name]
    calibration = table["no_wheels" if fault == "no_wheels" else "clean"]
    p, models, geometry, latent = infer(root, folder, selected, part, fault, video)
    if calibration["source"]["source"] == p.data.hashes["source"]:
        raise ValueError("no evaluation on the calibration panel")
    report, traces, events = screening.evaluate(
        models, geometry, p.support, p.actual, p.hit, calibration["thresholds"]
    )
    if fault == "blank" and p.support.any():
        raise ValueError("blank view authorized motion")
    if name == "test":
        report["paired"] = screening.bootstrap(events)
        report["primary"] = screening.primary(report["paired"])
    raw = forecast.package(p, models)
    actions = corpus.encode(traces)
    meta = dict(
        version="action-evaluation-1",
        name=name,
        part=part,
        video=video,
        fault=fault,
        models=selected.digest,
        calibration=identity,
        source=p.data.hashes,
        forecasts=digest(raw),
        actions=digest(actions),
        representations=latent,
        analysis=report,
        references=forecast.reference_errors(p) if fault != "no_wheels" else {},
    )
    doc = canonical(meta)
    for f, blob in (
        ("outcomes.npz", raw),
        ("actions.npz", actions),
        ("summary.json", doc),
    ):
        corpus.write_once(out / f, blob, verify)
    return digest(doc)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("locks", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("parts", nargs="+", choices=("calibration", *PANELS))
    p.add_argument("--primary", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--calibrated")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    fit.configure("cpu")
    selected = Selection.read(args.locks, args.primary, args.video)
    origin = args.out / "calibration"
    if "calibration" in args.parts:
        if len(args.parts) != 1 or args.calibrated:
            p.error("Run calibration separately, then supply its printed digest.")
        key = calibrate(args.root, args.models, selected, origin, verify=args.verify)
        print("calibration", key, flush=True)
        return
    if not args.calibrated:
        p.error("Supply the calibration SHA-256.")
    table = thresholds(origin / "thresholds.json", selected, args.calibrated)
    for part in args.parts:
        h = assess(
            args.root,
            args.models,
            selected,
            table,
            args.calibrated,
            args.out / part,
            part,
            verify=args.verify,
        )
        print(part, h, flush=True)


if __name__ == "__main__":
    main()
