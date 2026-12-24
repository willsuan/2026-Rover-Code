"""Pair every forecast with its original window. Keep selection and scoring separate."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse, seal

from .context import Context
from .dataset import SOURCES, load, split
from .forecast import Ensemble, assess, calibrate, fit_scale, same_fit, scale
from .kernel import Kernel
from .kinematics import fit
from .metrics import endpoint_errors, errors, macro, paired, summary
from .predict import Model


def training_record(path, parts):
    model = Model.load(path)
    info = parse((path / "model.json").read_bytes())
    raw = (path / "learning.jsonl").read_bytes()
    curve = [parse(line) for line in raw.splitlines()]
    if (
        set(model.context) != set(parts)
        or digest(raw) != info["curve_sha256"]
        or not curve
        or len(curve) != model.recipe["epochs"]
        or any(v["epoch"] != i + 1 for i, v in enumerate(curve))
        or info["selected"] != min(curve, key=lambda row: row["development"])
        or any(
            info[key] != {k: len(p[key].row) for k, p in parts.items()}
            for key in ("fit", "dev")
        )
    ):
        raise ValueError("training record")
    return model, info.get("teachers", [])


def report(table):
    return dict(
        macro=macro(table),
        pooled=summary(np.concatenate(list(table.values()))),
        transitory=macro({k: e[::3] for k, e in table.items()}),
        steady=macro(
            {k: e.reshape(-1, 3, 2)[:, 1:].reshape(-1, 2) for k, e in table.items()}
        ),
        by_condition={k: summary(e) for k, e in table.items()},
    )


def experiment(folder, teacher_dirs, student_dir, partition):
    if partition not in ("dev", "test"):
        raise ValueError("evaluation split")
    parts = {name: split(load(folder, name)) for name in SOURCES}
    teachers = []
    for path in teacher_dirs:
        model, parents = training_record(path, parts)
        if parents:
            raise ValueError("expected independent base models")
        teachers.append(model)
    committee = Ensemble(teachers)
    student, parents = training_record(student_dir, parts)
    ids = [m.identity for m in teachers]
    if parents != ids or not same_fit(committee.context, student.context):
        raise ValueError("distillation sources or calibration")
    calibration = {k: Context.fit(p["fit"]) for k, p in parts.items()}
    if not same_fit(calibration, committee.context):
        raise ValueError("training-only calibration could not be reproduced")

    dev = {k: committee.predict(k, p["dev"].query) for k, p in parts.items()}
    coeff = fit_scale((p["dev"], dev[k]) for k, p in parts.items())
    results, arrays, uncertainty = {}, {}, {}
    for k, rows in parts.items():
        train = rows["fit"]
        d = rows[partition]
        q = d.query
        prediction = dev[k] if partition == "dev" else committee.predict(k, q)
        context = calibration[k]
        series = {
            "direct": fit(train, "direct").predict(q),
            "lag": fit(train, "lag").predict(q),
            "polynomial": context.nominal.predict(q),
            "bounded": context.bounded.predict(q),
            **{
                f"member_{i + 1}": prediction.members[2 * i]
                for i in range(len(teachers))
            },
            "committee": prediction.path,
            "student": student.predict(k, q),
        }
        residuals = {key: errors(d, pred) for key, pred in series.items()}
        residuals["kernel"] = endpoint_errors(d, Kernel.fit(context, train).predict(q))
        arrays[k + "_row"] = d.row
        for method, value in residuals.items():
            results.setdefault(method, {})[k] = value
            arrays[f"{k}_errors_{method}"] = value
        if partition == "test":
            c = rows["calibration"]
            predicted = committee.predict(k, c.query)
            observed = errors(c, predicted.path)
            uncertainty[k] = {}
            for label, beta in (("constant", None), ("conditional", coeff)):
                radius = calibrate(observed, scale(predicted, beta))
                radii = scale(prediction, beta) * radius
                arrays[f"{k}_radii_{label}"] = radii
                uncertainty[k][label] = dict(
                    groups_calibrated=len(c.row) // 3,
                    factor=radius,
                    **assess(residuals["committee"], radii),
                )

    summaries = {key: report(value) for key, value in results.items()}
    comparisons = {
        name: {
            ref: paired(results[ref], results[name])
            for ref in ("polynomial", "kernel", "committee")
            if ref != name
        }
        for name in ("committee", "student")
    }
    archive = io.BytesIO()
    np.savez(archive, **arrays)
    return dict(
        scope="offline-drive-two-second",
        partition=partition,
        layout="per-recording endpoints in meters and radians",
        sources={k: spec[1] for k, spec in SOURCES.items()},
        models=ids,
        student=student.identity,
        scores=summaries,
        differences=comparisons,
        uncertainty=uncertainty,
        development_scale=coeff.tolist(),
        rows_sha256=digest(archive.getvalue()),
    ), archive.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--teachers", type=Path, nargs="+", required=True)
    p.add_argument("--student", type=Path, required=True)
    p.add_argument("--partition", choices=("dev", "test"), default="dev")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    result, archive = experiment(a.folder, a.teachers, a.student, a.partition)
    files = {"windows.npz": archive, "report.json": canonical(result) + b"\n"}
    if a.verify:
        for key, value in files.items():
            if (a.output / key).read_bytes() != value:
                raise ValueError(f"results differ in {key}")
    else:
        a.output.mkdir(parents=True, exist_ok=False)
        for name, value in files.items():
            seal(a.output / name, value)
    print(canonical({k: v["macro"] for k, v in result["scores"].items()}).decode())


if __name__ == "__main__":
    main()
