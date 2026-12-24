"""Recompute held-out forecast paths, paired intervention effects and failure tails."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse, seal

from .episodes import MATCHED, inventory
from .intervals import Envelope, Scale, deviations, features
from .motion import nominal
from .observations import History, Query, dataset, FUTURE
from .predict import Model
from .response import Population
from .scores import errors, describe, paired

PRIMARY = ("position_m", "yaw_rad", "average_m", "runout_error_m")


def model_record(folder, expected):
    folder = Path(folder)
    m = Model.load(folder)
    meta = parse((folder / "model.json").read_bytes())
    curve = (folder / "epochs.jsonl").read_bytes()
    entries = [parse(s) for s in curve.splitlines()]
    raw = (folder / "population.npz").read_bytes()
    if (
        meta["data"] != expected
        or digest(curve) != meta["curve"]
        or not entries
        or len(entries) != meta["recipe"]["epochs"]
        or any(row["epoch"] != i + 1 for i, row in enumerate(entries))
        or meta["selected"] != min(entries, key=lambda v: v["objective"])
        or digest(raw) != meta["population"]
    ):
        raise ValueError("training data, selection or prior changed")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        if sorted(z.files) != ["mean", "modes", "noise"]:
            raise ValueError("coefficient arrays")
        prior = Population(**dict(z))
    prior.validate()
    return m, prior, meta


def roster(root, paths):
    expected = {}
    for split in ("fit", "dev"):
        spec, _, fingerprint = inventory(Path(root) / split, split)
        expected[split] = dict(manifest=fingerprint, episodes=spec["episodes"])
    records = [model_record(folder, expected) for folder in paths]
    models = {m.kind: m for m, _, _ in records}
    if (
        set(models) != {"blind", "linear", "adaptive", "fixed"}
        or len(records) != 4
        or len({row[2]["population"] for row in records}) != 1
    ):
        raise ValueError("expected one model per variant and a common population")
    # Make the replay archive independent of the command-line folder order.
    order = ("blind", "fixed", "linear", "adaptive")
    return {k: models[k] for k in order}, records[0][1], expected


def screens(dev, calibration, m):
    if (
        dev.split != "dev"
        or calibration.split != "calibration"
        or dev.manifest == calibration.manifest
    ):
        raise ValueError("independent calibration set required")

    def predict(d):
        p = m.predict(d.query)
        return features(d.query, p), deviations(p.path, d.target.path)

    dx, dy = predict(dev)
    cx, cy = predict(calibration)
    return {
        key: Envelope.calibrate(Scale.fit(dx, dy, constant=key == "constant"), cx, cy)
        for key in ("constant", "conditional")
    }


def perturb(h: History, kind, seed):
    enc = h.encoder.copy()
    gyro = h.gyro.copy()
    if kind == "noise":
        rng = np.random.default_rng(seed)
        enc += rng.normal(0, 0.04, enc.shape)
        gyro += rng.normal(0, 0.01, gyro.shape)
    elif kind == "gyro_bias":
        gyro += 0.08
    elif kind == "late":
        enc[:, 1:] = enc[:, :-1].copy()
        gyro[:, 1:] = gyro[:, :-1].copy()
    elif kind == "encoder":
        enc[:, :, 0] += 3.0
    else:
        raise ValueError("unknown observation stress")
    return History(h.actions, enc, gyro)


def workload(d, models, prior):
    q = d.query
    estimates = {k: m.predict(q) for k, m in models.items()}
    paths = {
        "kinematic": nominal(q),
        "shared": prior.predict(q, adapt=False).path,
        "identified": prior.predict(q).path,
        **{k: v.path for k, v in estimates.items()},
    }
    return paths, estimates["adaptive"]


def contrast(a, b):
    return paired({k: a[k] for k in PRIMARY}, {k: b[k] for k in PRIMARY})


def faults(d, model):
    result = {}
    for kind in ("noise", "gyro_bias", "late", "encoder"):
        q = Query(perturb(d.query.history, kind, 4816), d.query.plan)
        p = model.predict(q)
        result[kind] = describe(errors(p.path, d.target.path))
    return result


def intervene(anchor, d):
    if (
        anchor.split != "reference"
        or d.split not in MATCHED[1:]
        or not all(
            np.array_equal(a, b)
            for a, b in (
                (d.query.history.actions, anchor.query.history.actions),
                (d.query.plan, anchor.query.plan),
            )
        )
    ):
        raise ValueError("interventions must preserve requests")
    delta = d.target.path[:, FUTURE - 1] - anchor.target.path[:, FUTURE - 1]
    return dict(
        mean_position_change_m=float(np.linalg.norm(delta[:, :2], axis=1).mean()),
        mean_yaw_change_rad=float(np.mean(abs(delta[:, 2]))),
    )


def history_metrics(d, p):
    sensor = p.measured[:, :FUTURE]
    rate = sensor[:, :, 2] - d.target.velocity[:, :FUTURE, 2]
    return dict(
        predicted_yaw_rate_mae_radps=float(np.mean(abs(rate))),
        with_low_load=int(d.target.low_load[:, :FUTURE].any(axis=1).sum()),
        with_body_contact=int(d.target.contact[:, :FUTURE].any(axis=1).sum()),
    )


def confirm_recipe(root):
    """Compare all shared settings including generator code and seed."""
    shared = None
    paired_size = None
    for split in ("fit", "dev", "calibration", "test", *MATCHED):
        recipe = parse((Path(root) / split / "recipe.json").read_bytes())
        common = {
            k: v
            for k, v in recipe.items()
            if k not in ("partition", "episodes", "chunk")
        }
        if shared is None:
            shared = common
        if common != shared or recipe["partition"] != split:
            raise ValueError("corpus recipes disagree")
        if split in MATCHED:
            if paired_size is None:
                paired_size = recipe["episodes"]
            if recipe["episodes"] != paired_size:
                raise ValueError("unequal matched series")


def report(root, paths):
    confirm_recipe(root)
    models, prior, expected = roster(root, paths)
    dev = dataset(root, "dev")
    calibration = dataset(root, "calibration")
    envelope = screens(dev, calibration, models["adaptive"])
    results = {}
    numerical = {}
    for split in ("test", *MATCHED):
        d = dataset(root, split)
        forecast, active = workload(d, models, prior)
        x = features(d.query, active)
        y = deviations(active.path, d.target.path)
        scores = {k: errors(path, d.target.path) for k, path in forecast.items()}
        adaptive = scores["adaptive"]
        for k, path in forecast.items():
            numerical[f"{split}_{k}"] = path
        numerical[f"{split}_actual"] = d.target.path
        for k, b in envelope.items():
            numerical[f"{split}_radius_{k}"] = b.radii(x)
        result = dict(
            manifest=d.manifest,
            drives=len(d.query.plan),
            errors={k: describe(e) for k, e in scores.items()},
            envelope={k: b.summary(x, y) for k, b in envelope.items()},
            diagnostics=history_metrics(d, active),
        )
        if split == "test":
            result["paired"] = {
                k: contrast(adaptive, score)
                for k, score in scores.items()
                if k != "adaptive"
            }
            result["history_stress"] = faults(d, models["adaptive"])
        elif split == "reference":
            ref = d
            reference_errors = adaptive
        else:
            result["intervention"] = intervene(ref, d)
            result["error_vs_reference"] = contrast(adaptive, reference_errors)
        results[split] = result
    record = io.BytesIO()
    np.savez_compressed(record, **numerical)
    summary = dict(
        scope="heldout-simulated-six-wheel",
        inputs=expected,
        models={k: m.identity for k, m in models.items()},
        calibration=calibration.manifest,
        results=results,
        archive=digest(record.getvalue()),
    )
    return summary, record.getvalue()


def evaluate(root, paths, folder, *, verify=False):
    folder = Path(folder)
    summary, archive = report(root, paths)
    items = {"paths.npz": archive, "report.json": canonical(summary) + b"\n"}
    if verify:
        for name, raw in items.items():
            if (folder / name).read_bytes() != raw:
                raise ValueError(f"evaluation mismatch in {name}")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        for name, raw in items.items():
            seal(folder / name, raw)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("drives", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("models", type=Path, nargs=4)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    result = evaluate(a.drives, a.models, a.output, verify=a.verify)
    print(
        canonical(
            {
                k: [v["position_m"]["mean"], v["yaw_rad"]["mean"]]
                for k, v in result["results"]["test"]["errors"].items()
            }
        ).decode()
    )


if __name__ == "__main__":
    main()
