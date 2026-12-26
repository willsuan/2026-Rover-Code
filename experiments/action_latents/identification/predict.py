"""Portable shared residual for five ways of observing prior motor behavior."""

from __future__ import annotations
import io
from pathlib import Path
from types import MappingProxyType

import numpy as np
from rover_replay.records import canonical, digest, parse
from . import design, memory

SEEDS = (821911, 821929, 821971)
BATCH = 64
EPOCHS = 24
HIDDEN = 32
OUTPUT = np.array([1.0, -1.0, -1.0, 1.0, 1.0], dtype="<f4")
RELATIVE = np.array([0.04, 0.03, 0.07, 0.04, 0.02], dtype="<f4")
for _v in (OUTPUT, RELATIVE):
    _v.flags.writeable = False
SHAPES = {
    "encode.weight": (HIDDEN, memory.CHANNELS),
    "encode.bias": (HIDDEN,),
    "context.weight": (HIDDEN, HIDDEN * 2),
    "context.bias": (HIDDEN,),
    "update.weight": (5, HIDDEN),
    "update.bias": (5,),
}


def code():
    names = (
        "memory.py",
        "predict.py",
        "dataset.py",
        "train.py",
        "record.py",
        "pad.py",
        "profiles.json",
        "../missing_rates/replay.py",
        "../portable.py",
        "../efficient/inputs.py",
        "../efficient/features.cpp",
    )
    return {k: digest((Path(__file__).parent / k).read_bytes()) for k in names}


def read_arrays(data):
    if len(data) > 80000:
        raise ValueError("invalid residual size")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        if sorted(z.files) != sorted(SHAPES):
            raise ValueError("missing parameter")
        out = {}
        for k, shape in SHAPES.items():
            x = z[k]
            if (
                x.shape != shape
                or x.dtype != np.float32
                or not np.isfinite(x).all()
                or abs(x).max() > 20
            ):
                raise ValueError("bad parameter " + k)
            x.flags.writeable = False
            out[k] = x
    return MappingProxyType(out)


def read(folder, signature, *, pilot=False):
    data = (folder / "fit.json").read_bytes()
    info = parse(data)
    if (
        digest(data) != signature
        or data != canonical(info)
        or info["version"] != "calibration-reader-1"
        or info["seeds"] != list(SEEDS)
        or info["files"] != code()
        or info["prior"] != design.FIT
        or info["pilot"] is not pilot
        or info["epochs"] != (2 if pilot else EPOCHS)
        or info["batch"] != BATCH
        or set(info["models"]) != {str(s) for s in SEEDS}
        or not pilot
        and info["counts"] != dict(fit=6144, dev=1024)
    ):
        raise ValueError("incompatible calibration fit")
    readers = []
    for seed in SEEDS:
        run = info["models"][str(seed)]
        weights = (folder / f"model-{seed}.npz").read_bytes()
        if (
            digest(weights) != run["weights"]
            or len(run["curve"]) != info["epochs"]
            or run["epoch"] != int(np.argmin(run["curve"])) + 1
        ):
            raise ValueError("wrong calibration checkpoint")
        readers.append(read_arrays(weights))
    return tuple(readers), info


def member(fields, weights):
    if (
        fields.dtype != np.float32
        or fields.shape[-3:] != (7, 4, memory.CHANNELS)
        or not np.isfinite(fields).all()
        or np.max(abs(fields)) > 100
    ):
        raise ValueError("seven calibrated forecasts expected")

    def dense(x, name):
        return x @ weights[name + ".weight"].T + weights[name + ".bias"]

    def activation(x):
        return x * (0.5 + 0.5 * np.tanh(x * 0.5))

    x = np.stack([fields, fields * memory.SIGN], -3)
    local = activation(dense(x, "encode"))
    prefix = local.cumsum(axis=-2) / np.arange(1, 5, dtype="f")[:, None]
    z = activation(dense(np.concatenate([local, prefix], axis=-1), "context"))
    raw = dense(z, "update")
    step = 0.5 * (raw[..., 0, :, :] + raw[..., 1, :, :] * OUTPUT) * RELATIVE
    step[..., :4] = step[..., :4].cumsum(axis=-2)
    return step


def adjust(fields, base, models):
    if not (
        len(models) == len(SEEDS)
        and base.shape == (*fields.shape[:-1], 5)
        and base.dtype == np.float32
        and np.isfinite(base).all()
    ):
        raise ValueError("incomplete correction inputs")
    estimates = np.stack([member(fields, k) for k in models])
    y = base + estimates.mean(0)
    y[..., 4] = np.maximum(y[..., 4], 0.0)
    if not np.isfinite(y).all():
        raise ValueError("infinite forecast")
    return y


def panel(dataset, models):
    out = []
    for j in range(0, len(dataset), 64):
        fields = dataset.fields[j : j + 64]
        base = np.broadcast_to(dataset.base[j : j + 64, None], (*fields.shape[:-1], 5))
        out.append(adjust(fields, base, models))
    return np.concatenate(out)
