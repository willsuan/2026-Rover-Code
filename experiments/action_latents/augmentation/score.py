"""Lock paired fits on development. Calibrate and test only the frozen comparison."""

from __future__ import annotations
import argparse
from pathlib import Path

from rover_replay.records import canonical, digest, parse
from .. import assessment as a
from .. import corpus, evaluation, fit, forecast, screening
from . import contrast, optimize

PANELS = ("test", "geometry", "lag_grip", "masked", "blank", "wrong_view", "gyro_bias")
PAIRS = (
    ("flow", "mirror"),
    ("mirror", "original"),
    ("flow", "noise"),
    ("flow", "shifted"),
    ("flow", "mean"),
    ("flow", "joint"),
)


def code():
    return {
        path: digest((Path(__file__).parent / path).read_bytes())
        for path in (
            "contrast.py",
            "score.py",
            "../assessment.py",
            "../screening.py",
            "../evaluation.py",
            "../../contact_study/screen.py",
        )
    }


def infer(root, original, fits, manifest, name):
    if name in ("dev", "calibration"):
        part, fault = name, "clean"
    elif name in PANELS:
        part, fault, _ = evaluation.PANELS[name]
    else:
        raise ValueError("unknown panel or missing wheel rates")
    source = evaluation.source_identity(root, part)
    group = forecast.panel(root, part, fault)
    if (
        len(group.data) != corpus.COUNTS[part]
        or source != group.data.hashes["source"]
        or name == "dev"
        and group.data.hashes != manifest["dev"]
        or name != "dev"
        and source in (manifest["dev"]["source"], manifest["train"]["source"])
        or name == "blank"
        and group.support.any()
    ):
        raise ValueError("inconsistent source or support")
    models, by_seed = {}, {}
    for key in optimize.ARMS:
        path = original if key == "original" else fits / key
        members, _, latent = forecast.run_models(
            group,
            path,
            fit.ENSEMBLE,
            pinned=manifest["models"][key],
            diagnostics=name == "dev",
        )
        models[key] = members["ensemble"]
        if name == "dev":
            by_seed[key] = {
                seed: dict(
                    accuracy=a.accuracy(members[seed], group.actual, group.hit),
                    retrieval=latent[seed]["retrieval"],
                )
                for seed in fit.ENSEMBLE
            }
    return group, models, by_seed


def record(group, models, *, calibration=None):
    if set(models) != set(optimize.ARMS):
        raise ValueError("incomplete augmentation panel")
    report, trace, statistics = contrast.endpoints(
        models,
        group.references()[1].probability,
        group.support,
        group.actual,
        group.hit,
        calibration,
    )
    comparisons = contrast.paired(statistics, PAIRS)
    return dict(
        models=report,
        paired=comparisons,
        positive=int(group.hit.any(1).sum()),
        groups=len(group.data),
        supported=int(group.support.sum()),
    ), corpus.encode(trace)


def develop(root, original, fits, signature, out, verify=False):
    manifest = optimize.read(fits, signature)
    group, models, by_seed = infer(root, original, fits, manifest, "dev")
    report, actions = record(group, models)
    estimates = forecast.package(group, models)
    raw = canonical(
        dict(
            version="augmented-dev-1",
            name="dev",
            guard="support",
            source=group.data.hashes,
            fit=signature,
            forecasts=digest(estimates),
            actions=digest(actions),
            analysis=report,
            members=by_seed,
        )
    )
    for path, content in (
        ("dev.json", raw),
        ("forecasts.npz", estimates),
        ("actions.npz", actions),
    ):
        corpus.write_once(out / path, content, verify)
    selection = canonical(
        dict(
            version="augmented-selection-1",
            code=code(),
            fit=signature,
            models=manifest["models"],
            primary=optimize.PRIMARY,
            development=digest(raw),
        )
    )
    corpus.write_once(out / "augmentation.json", selection, verify)
    return digest(selection)


def unlock(folder, signature, video, selection, *, locks=optimize.LOCKS):
    # Prove both prior navigation suites and this separate study were locked.
    first = evaluation.Selection.read(locks, optimize.PRIMARY, video)
    raw = (locks / "augmentation.json").read_bytes()
    chosen = parse(raw)
    if (
        digest(raw) != selection
        or canonical(chosen) != raw
        or chosen["code"] != code()
        or chosen["version"] != "augmented-selection-1"
        or chosen["fit"] != signature
        or chosen["primary"] != optimize.PRIMARY
    ):
        raise ValueError("incomplete study lock")
    manifest = optimize.read(folder, signature)
    if manifest["models"] != chosen["models"]:
        raise ValueError("changed model list")
    return manifest, digest(
        canonical(dict(original=first.digest, augmentation=selection))
    )


def calibrate(root, original, fits, manifest, selection, out, verify=False):
    p, models, _ = infer(root, original, fits, manifest, "calibration")
    gates = screening.calibrate(
        models, p.references()[1].probability, p.support, p.actual, p.hit
    )
    estimates = forecast.package(p, models)
    doc = canonical(
        dict(
            version="augmented-thresholds-1",
            selection=selection,
            thresholds=gates,
            forecasts=digest(estimates),
            source=p.data.hashes,
        )
    )
    corpus.write_once(out / "forecasts.npz", estimates, verify)
    corpus.write_once(out / "thresholds.json", doc, verify)
    return digest(doc)


def read_cutoffs(path, expected, selection):
    raw = path.read_bytes()
    info = parse(raw)
    if (
        canonical(info) != raw
        or digest(raw) != expected
        or info["version"] != "augmented-thresholds-1"
        or info["selection"] != selection
        or set(info["thresholds"]["models"]) != set(optimize.ARMS)
    ):
        raise ValueError("invalid calibration")
    return info


def evaluate(
    root,
    original,
    fits,
    manifest,
    selection,
    out,
    name,
    thresholds,
    identity,
    verify=False,
):
    if name not in PANELS or thresholds["selection"] != selection:
        raise ValueError("wrong evaluation request")
    p, models, _ = infer(root, original, fits, manifest, name)
    if p.data.hashes["source"] == thresholds["source"]["source"]:
        raise ValueError("panel overlap")
    analysis, actions = record(p, models, calibration=thresholds["thresholds"])
    if name == "test":
        analysis["improved"] = contrast.better(analysis["paired"]["flow-mirror"])
    estimates = forecast.package(p, models)
    report = canonical(
        dict(
            version="augmented-test-1",
            selection=selection,
            thresholds=identity,
            name=name,
            source=p.data.hashes,
            forecasts=digest(estimates),
            actions=digest(actions),
            analysis=analysis,
        )
    )
    for path, content in (
        ("summary.json", report),
        ("actions.npz", actions),
        ("forecasts.npz", estimates),
    ):
        corpus.write_once(out / path, content, verify)
    return digest(report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "original", "fits", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("stage", choices=("dev", "calibration", "test"))
    p.add_argument("--fit", required=True)
    p.add_argument("--video")
    p.add_argument("--unlock")
    p.add_argument("--calibration")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    fit.configure("cpu")
    if args.stage == "dev":
        result = develop(
            args.root, args.original, args.fits, args.fit, args.out / "dev", args.verify
        )
        print("dev", result)
        return
    if not args.video or not args.unlock:
        p.error("locked navigation and augmentation required")
    manifest, selection = unlock(args.fits, args.fit, args.video, args.unlock)
    params = (args.root, args.original, args.fits, manifest, selection)
    if args.stage == "calibration":
        result = calibrate(*params, args.out / "calibration", args.verify)
        print("calibration", result)
        return
    if not args.calibration:
        p.error("calibration identity required")
    table = read_cutoffs(
        args.out / "calibration" / "thresholds.json", args.calibration, selection
    )
    for name in PANELS:
        result = evaluate(
            *params, args.out / name, name, table, args.calibration, args.verify
        )
        print(name, result, flush=True)


if __name__ == "__main__":
    main()
