"""Numeric checkpoints for the response population and optical readout."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
import numpy as np

from rover_replay.records import canonical, digest, parse
from . import response, photometry

SEEDS = (671501, 671519, 671533)
EPOCHS = 32
SHAPES = {
    "0.weight": (64, photometry.WIDTH),
    "0.bias": (64,),
    "2.weight": (32, 64),
    "2.bias": (32,),
    "4.weight": (2, 32),
    "4.bias": (2,),
}


def code():
    names = (
        "archive.py",
        "response.py",
        "photometry.py",
        "train.py",
        "../association/motion.py",
        "../render.py",
        "../corpus.py",
        "../../rover_dynamics/observations.py",
        "../../rover_dynamics/response.py",
        "../../terrain_forecast/sensor.py",
    )
    return {k: digest((Path(__file__).parent / k).read_bytes()) for k in names}


def arrays(blob, names, dt):
    if len(blob) > 300000:
        raise ValueError("checkpoint size")
    result = {}
    with np.load(BytesIO(blob), allow_pickle=False) as z:
        if sorted(z.files) != sorted(names):
            raise ValueError("missing or duplicate parameter")
        for k, shape in names.items():
            x = z[k]
            if (
                x.shape != shape
                or x.dtype != dt
                or not np.isfinite(x).all()
                or abs(x).max() > 20
            ):
                raise ValueError("bad " + k)
            x.flags.writeable = False
            result[k] = x
    return MappingProxyType(result)


@dataclass(frozen=True)
class Reader:
    family: response.Family
    members: tuple
    training: dict
    identity: str

    @classmethod
    def load(cls, path, expected, *, pilot=False):
        blob = (path / "fit.json").read_bytes()
        cfg = parse(blob)
        if (
            canonical(cfg) != blob
            or digest(blob) != expected
            or cfg["version"] != "response-1"
            or cfg["files"] != code()
            or cfg["pilot"] is not pilot
            or cfg["epochs"] != (2 if pilot else EPOCHS)
            or cfg["seeds"] != list(SEEDS)
            or set(cfg["runs"]) != {str(i) for i in SEEDS}
            or cfg["source"]["fit"] == cfg["source"]["dev"]
            or not pilot
            and cfg["counts"] != dict(fit=6144, dev=1024)
        ):
            raise ValueError("unexpected rate fit")
        raw = (path / "response.npz").read_bytes()
        if digest(raw) != cfg["response"]:
            raise ValueError("changed response")
        model = response.Family(
            **arrays(
                raw,
                dict(
                    mean=(2 * response.TAPS, 7),
                    modes=(2 * response.TAPS, 7, response.RANK),
                ),
                np.float64,
            )
        )
        members = []
        for seed in SEEDS:
            raw = (path / f"optical-{seed}.npz").read_bytes()
            run = cfg["runs"][str(seed)]
            if (
                digest(raw) != run["weights"]
                or len(run["curve"]) != cfg["epochs"]
                or run["epoch"] != 1 + int(np.argmin([r["loss"] for r in run["curve"]]))
            ):
                raise ValueError("unexpected camera parameters")
            members.append(arrays(raw, SHAPES, np.float32))
        return cls(model, tuple(members), cfg, expected)
