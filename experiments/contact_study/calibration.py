"""Freeze split-conformal thresholds against a sealed model and cache inventory."""

from __future__ import annotations
import argparse
from pathlib import Path

from rover_replay.records import canonical, digest, parse, seal
from . import dataset, predict, screen


def load_panel(cache, folder):
    ctx = None
    training = {}
    for part in ("fit", "dev"):
        info, _, signature = dataset.inventory(cache, part)
        design = dataset.identity(info)
        if ctx is not None and design != ctx:
            raise ValueError("inconsistent training contexts")
        training[part] = signature
        ctx = design
    models = {}
    for name in predict.MEMBERS:
        source = Path(folder) / name
        data = (source / "model.json").read_bytes()
        desc = parse(data)
        curve = (source / "curve.jsonl").read_bytes()
        if (
            desc["training"] != training
            or desc["curve"] != digest(curve)
            or desc["selected"]
            != min((parse(x) for x in curve.splitlines()), key=lambda r: r["brier"])
        ):
            raise ValueError("incompatible selection or training data")
        models[name] = predict.Model.load(
            source, name, context=digest(canonical(ctx)), manifest=digest(data)
        )
    return ctx, models


def load_split(root, part, context):
    info, _, signature = dataset.inventory(root, part)
    if dataset.identity(info) != context:
        raise ValueError("different contact scoring context")
    data, check = dataset.read(root, part, expected=info)
    if check != signature:
        raise ValueError("changed input for contact scoring")
    return data, signature, info


def recipe(context, models, signature):
    return dict(
        format="scene-calibration-1",
        scope="synthetic",
        context=context,
        source=signature,
        models={name: m.identity for name, m in models.items()},
        rules={
            Path(m.__file__).name: digest(Path(m.__file__).read_bytes())
            for m in (predict, screen)
        }
        | {"calibration.py": digest(Path(__file__).read_bytes())},
    )


def thresholds(scores, supported, contact):
    if sorted(scores) != sorted(predict.METHODS):
        raise ValueError("incomplete risk panel")
    return {
        str(level): {
            name: vars(screen.calibrate(risk, supported, contact, level))
            for name, risk in scores.items()
        }
        for level in screen.LEVELS
    }


def fit(root, models, context):
    d, signature, _ = load_split(root, "calibration", context)
    estimates = predict.score_models(models, d.scores, d.timeline)
    return dict(
        recipe=recipe(context, models, signature),
        scenes=len(d.truth),
        levels=thresholds(estimates, d.supported, d.contact),
    )


def freeze(cache, models_folder, out, *, verify=False):
    ctx, models = load_panel(cache, models_folder)
    result = fit(cache, models, ctx)
    blob = canonical(result) + b"\n"
    if verify:
        if Path(out).read_bytes() != blob:
            raise ValueError("calibration replay mismatch")
    else:
        seal(Path(out), blob)
    return digest(blob)


def checked(cache, folder, source):
    raw = Path(source).read_bytes()
    ctx, models = load_panel(cache, folder)
    computed = fit(cache, models, ctx)
    if raw != canonical(computed) + b"\n":
        raise ValueError("calibration does not match the models and data")
    return ctx, models, computed["levels"], digest(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "models", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    print(freeze(a.cache, a.models, a.out, verify=a.verify))


if __name__ == "__main__":
    main()
