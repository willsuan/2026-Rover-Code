"""Extract inference-only arrays from the original, verified training outputs."""

from __future__ import annotations
import argparse
import io
from pathlib import Path
import numpy as np

from rover_replay.records import digest
from .. import predict, study, train
from . import runtime


def extract(roster, name):
    if name not in runtime.KINDS:
        raise ValueError("unsupported residual")
    plant = roster.saturated
    if not plant.nonlinear or len(roster.models[name]) != 3:
        raise ValueError("frozen ensemble required")
    fit = {
        "lag": np.array(plant.lag, np.int32),
        "persistence": np.array(plant.persistence, float),
        "plant": np.ascontiguousarray(plant.weights, dtype=float),
        "bank": np.ascontiguousarray(roster.commands.coefficient, dtype=float),
    }
    nets = []
    for model in roster.models[name]:
        full = train.arrays(model)
        nets.append({k: np.ascontiguousarray(full[k]) for k in runtime.NETWORK})
    return fit, tuple(nets)


def package(fit, models, name, selection):
    if name not in runtime.KINDS or len(models) != 3 or len(selection) != 64:
        raise ValueError("invalid export")
    tag = bytes([1, runtime.KINDS.index(name)]) + bytes.fromhex(selection)
    arrays = {"id": np.frombuffer(tag, dtype=np.uint8), **fit}
    for i, model in enumerate(models):
        arrays.update({str(i) + "." + k: v for k, v in model.items()})
    out = io.BytesIO()
    np.savez_compressed(out, **arrays)
    raw = out.getvalue()
    runtime.unpack(raw, digest(raw), selection, name)
    return raw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "selection", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--expected", required=True)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    train.setup(train.SEEDS[0])
    roster = predict.Roster.load(a.weights)
    decision = study.validate(a.selection.read_bytes(), a.expected, roster)
    if decision["chosen"] != ["saturated", "teacher"]:
        raise ValueError("different selected predictors")
    for name in runtime.KINDS:
        raw = package(*extract(roster, name), name, a.expected)
        print(name, len(raw), train.write(a.out / (name + ".npz"), raw, a.verify))


if __name__ == "__main__":
    main()
