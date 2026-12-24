"""Check frozen inputs, measure predictive accuracy and replay plan choices."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np

from rover_dynamics.scores import distribution
from rover_replay.records import canonical, digest, parse, seal
from .corpus import catalog
from .dataset import load
from .decisions import GOALS, compare, forecast, ranking
from .linear import Correction, gate
from .predict import Model

EVALUATION = ("test", "high", "degraded", "ranking", "combined")
NEURAL = ("blind", "ordinary", "paired")
RIDGE = 1e-6


def lineage(corpus, cache, names):
    """Match each cache to the raw manifest, generator, and common base model."""
    shared = None
    inputs = {}
    for name in names:
        spec, _, raw = catalog(corpus, name)
        folder = Path(cache) / name
        blob = (folder / "manifest.json").read_bytes()
        info = parse(blob)["recipe"]
        common = {
            k: v
            for k, v in spec.items()
            if k not in ("groups", "chunk", "plans", "split")
        }
        common["motion"] = info["model"]
        if shared is None:
            shared = common
        if (
            info["source"] != raw
            or info["groups"] != spec["groups"]
            or info["plans"] != spec["plans"]
            or info["split"] != name
            or common != shared
            or spec["groups"] < 2
        ):
            raise ValueError("mismatched simulation or projection")
        inputs[name] = dict(manifest=digest(blob), groups=spec["groups"])
    return shared["motion"], inputs


def read_models(root, base, inputs):
    records = {}
    common = None
    expected = {k: inputs[k] for k in ("fit", "dev")}
    for key in NEURAL:
        folder = Path(root) / key
        model = Model.load(folder, base_model=base)
        meta = parse((folder / "model.json").read_bytes())
        raw = (folder / "curve.jsonl").read_bytes()
        rows = [parse(line) for line in raw.splitlines()]
        recipe = meta["recipe"]
        shared = {k: v for k, v in recipe.items() if k not in ("paired", "vision")}
        if common is None:
            common = shared
        if (
            shared != common
            or meta["data"] != expected
            or meta["history"] != digest(raw)
            or len(rows) != recipe["epochs"]
            or not rows
            or any(row["epoch"] != i + 1 for i, row in enumerate(rows))
            or min(rows, key=lambda r: r["objective"]) != meta["selected"]
            or model.vision != (key != "blind")
            or recipe["paired"] != (0.5 if key == "paired" else 0.0)
        ):
            raise ValueError("training identity, experiment or model selection")
        records[key] = model
    return records


def fitting(cache):
    data = load(cache, "fit")
    return {
        name: Correction.fit(data, vision=name == "height", ridge=RIDGE)
        for name in ("ridge", "height")
    }


def predict(x, baselines, networks):
    """Forecast using only start-time measurements. Bound transient tensor sizes."""
    paths = {"motion": x.baseline}
    tilt = {}
    blocks = [slice(i, i + 192) for i in range(0, len(x.baseline), 192)]
    for k, rule in baselines.items():
        paths[k] = np.concatenate([rule.predict(x.take(s)) for s in blocks])
    for k, net in networks.items():
        pred = [net.predict(x.take(s)) for s in blocks]
        paths[k] = np.concatenate([p.path for p in pred])
        tilt[k] = np.concatenate([p.tilt for p in pred])
    return paths, tilt


def assess(d, baselines, networks):
    for common in (d.x.dynamics, d.x.baseline):
        a = d.grouped(common)
        if not np.array_equal(a[:, 1:], np.broadcast_to(a[:, :1], a[:, 1:].shape)):
            raise ValueError("siblings have unequal motion inputs")
    estimates, tilts = predict(d.x, baselines, networks)
    metrics = {}
    independent = {}
    for k, path in estimates.items():
        metrics[k], independent[k] = forecast(path, d)
        if k in tilts:
            metrics[k]["peak_tilt_error_rad"] = distribution(
                abs(tilts[k].max(1) - d.tilt.max(1))
            )
    numeric = dict(
        actual=d.path,
        actual_tilt=d.tilt,
        contact=d.contact.astype(bool),
        observed=d.x.observed,
        support=gate(d.x),
        **estimates,
        **{k + "_tilt": v for k, v in tilts.items()},
    )
    result = dict(
        groups=d.groups,
        plans=d.plans,
        outcomes=len(d.path),
        errors=metrics,
        non_tire_contact=int(d.contact.any(axis=1).sum()),
        missing_plane=int((~d.x.observed).sum()),
        never_supported=int((~numeric["support"][:, -1]).sum()),
        observed_fraction=float((d.x.sensors[..., 1] > 0).mean()),
    )
    if d.plans > 1:
        stats, values, indices = ranking(d, estimates)
        result["ranking"] = stats
        for k, x in values.items():
            independent.setdefault(k, {}).update(x)
        numeric.update({k + "_choice": v.astype(np.uint8) for k, v in indices.items()})
    result["paired"] = compare(independent)
    return result, numeric


def report(corpus, cache, models):
    base, inputs = lineage(corpus, cache, ("fit", "dev", *EVALUATION))
    nets = read_models(models, base, inputs)
    rules = fitting(cache)
    archive = {k + "_coefficients": v.coefficients for k, v in rules.items()}
    scores = {}
    for split in EVALUATION:
        d = load(cache, split)
        if d.base_model != base or d.fingerprint != inputs[split]["manifest"]:
            raise ValueError("projection identity")
        scores[split], values = assess(d, rules, nets)
        archive.update({split + "_" + k: v for k, v in values.items()})
        del d
    buf = io.BytesIO()
    np.savez_compressed(buf, **archive)
    result = dict(
        scope="simulated-matched-stereo",
        inputs=inputs,
        motion=base,
        models={k: v.identity for k, v in nets.items()},
        ridge=RIDGE,
        goals=GOALS.tolist(),
        results=scores,
        archive=digest(buf.getvalue()),
    )
    return result, buf.getvalue()


def evaluate(corpus, cache, models, output, *, verify=False):
    result, raw = report(corpus, cache, models)
    target = Path(output)
    if not verify:
        target.mkdir(parents=True, exist_ok=False)
    for name, blob in (("paths.npz", raw), ("report.json", canonical(result) + b"\n")):
        if verify:
            if (target / name).read_bytes() != blob:
                raise ValueError("evaluation changed in " + name)
        else:
            seal(target / name, blob)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    r = evaluate(a.corpus, a.cache, a.models, a.output, verify=a.verify)
    print(
        canonical(
            {
                k: [v["all"]["position_m"]["mean"], v["all"]["yaw_rad"]["mean"]]
                for k, v in r["results"]["test"]["errors"].items()
            }
        ).decode()
    )


if __name__ == "__main__":
    main()
