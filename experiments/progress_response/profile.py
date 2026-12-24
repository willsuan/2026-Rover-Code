"""Portable motion and forecast readers selected on synthetic development data."""

from __future__ import annotations

import argparse
from base64 import b64decode
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ground_motion import inputs, model as motion, profile as earlier
from rover_replay.records import canonical, parse, seal, digest
from visual_response import profile as prior
from wheel_localization.export import encode
from . import features as F, model as M

PATH = Path(__file__).with_name("low-progress-1.json")
PROFILE = "bea69e7232751d2e416ed73cb221669d788bb36dd789c40ef0659b2e3726fa6a"


def pipeline():
    return dict(
        earlier=earlier.PROFILE,
        forecast=prior.PROFILE,
        modules={
            m.__name__: digest(Path(m.__file__).read_bytes())
            for m in (inputs, motion, F, M)
        },
        period_ms=100,
        history=20,
        horizon=20,
    )


def package(search, rendered, ground, observers, slip, evidence, models, selection):
    from slip_recovery import dataset as D, predict as Q, evaluate as E
    from . import evaluate

    data = D.Inputs(search, rendered, ground)
    chosen = Q.select(data, observers)
    _, record = E.collect(data, chosen)
    if (
        chosen.raw != (slip / "choice.json").read_bytes()
        or record != (slip / "calibration.json").read_bytes()
    ):
        raise ValueError("different observer selection")
    spec, nets, _ = evaluate.calibration(evidence, models, pilot=False)
    if selection.read_bytes() != canonical(spec) + b"\n":
        raise ValueError("different forecast selection")
    gate = chosen.nets[chosen.winner]
    if gate.mode != "dual":
        raise ValueError("expected both camera streams")

    def pack(net):
        return dict(key=net.key, weights={k: encode(w) for k, w in net.weights.items()})

    return (
        canonical(
            dict(
                format="low-progress-1",
                scope="synthetic",
                pipeline=pipeline(),
                observer=dict(
                    **pack(gate),
                    name=chosen.winner,
                    choice=digest(chosen.raw),
                    calibration=digest(record),
                    cut=parse(record)["cuts"]["worst"],
                ),
                response={
                    kind: dict(
                        **pack(nets[kind][seed]), seed=seed, cut=spec["cuts"][kind]
                    )
                    for kind, seed in spec["chosen"].items()
                },
                selected=digest(canonical(spec) + b"\n"),
            )
        )
        + b"\n"
    )


@dataclass(frozen=True)
class Readers:
    observer: motion.Model
    observer_factor: float
    models: dict
    factors: dict


def decode(raw):
    if digest(raw) != PROFILE:
        raise ValueError("profile bytes changed")
    doc = parse(raw)
    if (
        doc["format"] != "low-progress-1"
        or doc["scope"] != "synthetic"
        or doc["pipeline"] != pipeline()
        or set(doc["response"]) != set(F.TYPES)
    ):
        raise ValueError("different motion pipeline")

    def weights(d, shapes):
        if set(d) != set(shapes):
            raise ValueError("missing reader parameters")
        return {
            k: np.frombuffer(b64decode(v, validate=True), "<f4").reshape(shapes[k])
            for k, v in d.items()
        }

    record = doc["observer"]
    gate = motion.Model(
        "dual", weights(record["weights"], motion.shapes("dual")), record["key"]
    )
    models = {
        kind: M.Model(kind, weights(d["weights"], M.schema()), d["key"])
        for kind, d in doc["response"].items()
    }
    return Readers(
        gate, record["cut"], models, {k: v["cut"] for k, v in doc["response"].items()}
    )


def load():
    return decode(PATH.read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    names = (
        "search",
        "rendered",
        "ground",
        "observers",
        "slip",
        "evidence",
        "models",
        "selection",
    )
    for name in (*names, "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    raw = package(*(getattr(a, k) for k in names))
    if a.verify:
        if a.out.read_bytes() != raw:
            raise ValueError("different export")
        decode(raw)
    else:
        seal(a.out, raw)
    print(digest(raw), len(raw))


if __name__ == "__main__":
    main()
