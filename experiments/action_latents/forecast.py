"""Deterministic per-start forecasts, frozen before contact calibration.

Predictions and choices are made from camera history, rate and demand tensors
only. Teacher and outcome statistics are computed in a separate diagnostic pass.
"""

from __future__ import annotations
from dataclasses import dataclass
import io

import numpy as np
import torch
from rover_replay.records import canonical, digest, parse
from . import assessment as scores
from . import cache, capacity, corpus, fit, network, table
from .assessment import Forecast


@dataclass(frozen=True)
class Panel:
    raw: dict
    data: table.Table

    @property
    def hit(self):
        return self.data.targets["contact"].numpy()

    @property
    def actual(self):
        return self.data.targets["physical"].numpy()

    @property
    def support(self):
        return self.raw["support"]

    def references(self):
        base = self.data.inputs["prior"].numpy()
        previous = Forecast(base, self.raw["risk"])
        link = Forecast(base, np.clip(0.5 * self.raw["link"], 0.0, 1.0))
        return previous, link


def panel(root, part, fault="clean", video=None):
    rows, h = cache.read(root / "source", root / "observations", part, fault)
    d = table.load(root, part, video=video, fault=fault)
    if d.hashes["observations"] != h:
        raise ValueError("observation identity")
    # Preserve only arrays required for reference forecasts and admission.
    data = {k: rows[k] for k in ("support", "link", "risk", "rigid", "adaptive")}
    return Panel(data, d)


def reference_errors(p):
    def measure(path):
        d = path[:, :, 4::5].astype(float) - p.actual[..., :3]
        distance = np.linalg.norm(d[..., :2], axis=-1)
        return dict(
            endpoint_m=scores.stats(distance[:, :, -1]),
            path_m=scores.stats(distance),
            heading_rad=scores.stats(abs(scores.wrapped(d[:, :, -1, 2]))),
        )

    return {k: measure(p.raw[k]) for k in ("rigid", "adaptive")}


@torch.no_grad()
def infer(net, data, *, batch=128):
    if net.design.wheels != (data.fault != "no_wheels"):
        raise ValueError("wrong observation contract")
    goals = fit.goals("cpu")
    pieces = []
    for first in range(0, len(data), batch):
        x = {k: v[first : first + batch] for k, v in data.inputs.items()}
        result = net(x, goals)
        pieces.append(result)
    result = {k: torch.cat([p[k] for p in pieces], 0) for k in pieces[0]}
    forecast = Forecast(
        result["physical"].numpy(),
        result["logit"].double().sigmoid().numpy(),
        result["direct"].softmax(-1).numpy(),
        result["cost"].numpy(),
    )
    return forecast.check(len(data)), result


@torch.no_grad()
def latent_diagnostics(teacher, result, data):
    measured = []
    for first in range(0, len(data), 128):
        target = {
            k: v[first : first + 128]
            for k, v in data.targets.items()
            if k in ("readings", "views")
        }
        measured.append(network.target(teacher, target))
    target = torch.cat(measured)
    pred = result["latent"]
    return dict(
        encoder=capacity.description(result["encoder"][:, -1]),
        projection=capacity.description(result["projection"][:, -1]),
        # Always one vector per start in these ranks, using the center command.
        target=capacity.description(target[:, 3, -1]),
        prediction=capacity.description(pred[:, 3, -1]),
        retrieval=scores.retrieval(pred.numpy(), target.numpy()),
    )


def record(data):
    return {
        k: v.numpy()
        for k, v in data.targets.items()
        if k in ("physical", "stamp", "contact")
    }


def run_models(group, folder, names, *, pinned=None, diagnostics=False):
    forecasts = {}
    identities = {}
    latent = {}
    for name in names:
        net, teacher, desc, signature = fit.load(
            folder, name, expected=pinned[name] if pinned is not None else None
        )
        recipe = desc["recipe"]
        if group.data.part == "dev" and group.data.fault in ("clean", "no_wheels"):
            for key, value in recipe["dev"].items():
                if (
                    key == "frozen"
                    and "frozen" in group.data.hashes
                    and group.data.hashes[key] != value
                ):
                    # Explicit precision comparison always binds a pinned fit.
                    if pinned is None:
                        raise ValueError("different frozen features")
                elif group.data.hashes.get(key) != value:
                    raise ValueError("different development data")
        if name in forecasts:
            raise ValueError("repeated model")
        forecasts[name], parts = infer(net, group.data)
        identities[name] = signature
        if diagnostics:
            latent[name] = latent_diagnostics(teacher, parts, group.data)
    if all(k in forecasts for k in fit.ENSEMBLE):
        forecasts["ensemble"] = scores.ensemble([forecasts[k] for k in fit.ENSEMBLE])
    return forecasts, identities, latent


def package(panel, forecasts):
    rows = dict(**record(panel.data), support=panel.support, link=panel.raw["link"])
    for name, out in forecasts.items():
        for k, v in vars(out).items():
            if v is not None:
                rows[f"{name}.{k}"] = v
    return corpus.encode(rows)


def unpack(blob):
    with np.load(io.BytesIO(blob), allow_pickle=False) as arrays:
        data = dict(arrays)
    models = {}
    for name in sorted({k.split(".")[0] for k in data if "." in k}):
        fields = {
            k.split(".")[1]: a for k, a in data.items() if k.startswith(name + ".")
        }
        models[name] = Forecast(**fields).check(len(data["physical"]))
    return {k: v for k, v in data.items() if "." not in k}, models


def develop(root, models, output, names, *, video=None, verify=False):
    """Export development forecasts and every choice needed to freeze the fits."""
    setup = fit.options(names[0], video)
    if any(fit.options(k, video)["fault"] != setup["fault"] for k in names):
        raise ValueError("keep missing-encoder comparison separate")
    if (
        any(fit.VARIANTS[k].image in ("both", "frozen") for k in names)
        and video is None
    ):
        raise ValueError("pretrained features required")
    p = panel(root, "dev", setup["fault"], video)
    forecasts, identities, latent = run_models(p, models, names, diagnostics=True)
    results = {}
    if setup["fault"] == "clean":
        forecasts["paired"] = p.references()[0]
    for key, pred in forecasts.items():
        accuracy = scores.accuracy(pred, p.actual, p.hit)
        result = dict(accuracy=accuracy, unscreened={})
        for method, ranks in pred.ranks().items():
            result["unscreened"][method] = scores.choices(
                ranks, p.support, p.actual, p.hit
            )[0]
        results[key] = result
    raw = package(p, forecasts)
    report = dict(
        source=p.data.hashes,
        groups=len(p.data),
        models=identities,
        video=video,
        fault=p.data.fault,
        analysis=results,
        representations=latent,
        baseline=reference_errors(p),
        forecasts=digest(raw),
    )
    stamp = canonical(report)
    corpus.write_once(output / "dev.npz", raw, verify)
    corpus.write_once(output / "dev.json", stamp, verify)
    return digest(stamp)


def freeze(dev_records, folder, out, *, verify=False, full=True):
    """Pin once, before any held-out evaluation."""
    docs, ids = {}, {}
    sources = set()
    if not dev_records:
        raise ValueError("no development evidence")
    for path in dev_records:
        raw = (path / "dev.json").read_bytes()
        report = parse(raw)
        if (
            canonical(report) != raw
            or report["forecasts"] != digest((path / "dev.npz").read_bytes())
            or report["groups"] != corpus.COUNTS["dev"]
            and full
        ):
            raise ValueError("development report")
        sources.add(report["source"]["source"])
        if len(sources) > 1 or not report["models"]:
            raise ValueError("mismatched development sources")
        for name, h in report["models"].items():
            if name in ids:
                raise ValueError("duplicate fit")
            _, _, desc, identity = fit.load(folder, name, expected=h)
            rule = desc["recipe"]
            if full and (
                rule["epochs"] != 24
                or rule["batch"] != 64
                or rule["groups"] != [6144, 1024]
            ):
                raise ValueError("incomplete fitting protocol")
            if rule["dev"] != report["source"]:
                raise ValueError("unmatched data")
            docs[name] = digest(raw)
            ids[name] = identity
    if "student" in ids:
        _, _, student, _ = fit.load(folder, "student")
        if student["recipe"]["tutors"] != {k: ids[k] for k in fit.ENSEMBLE}:
            raise ValueError("distillation identity")
    rules = dict(version="action-lock-1", models=ids, dev=docs, full=full)
    data = canonical(rules)
    corpus.write_once(out, data, verify)
    return digest(data)


def lock(path, expected):
    raw = path.read_bytes()
    value = parse(raw)
    if (
        digest(raw) != expected
        or canonical(value) != raw
        or value["version"] != "action-lock-1"
        or value["full"] is not True
        or not value["models"]
        or set(value["models"]) != set(value["dev"])
    ):
        raise ValueError("need a full frozen comparison")
    return value["models"]
