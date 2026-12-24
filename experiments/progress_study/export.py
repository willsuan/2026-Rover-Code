"""Export the selected scalar monitor and its fixed operating point."""

from __future__ import annotations
import argparse
from pathlib import Path

from rover_replay.records import canonical, digest, seal
from . import features, evaluate


def build(tapes, models, calibration):
    specs, weights = evaluate.parameters(tapes, models, calibration)
    w = weights["linear"].state
    return (
        canonical(
            dict(
                format="offline-progress-1",
                scope="synthetic",
                model="linear",
                calibration=evaluate.FROZEN,
                features=features.NAMES,
                threshold=specs["linear"]["threshold"],
                mean=w["mean"].tolist(),
                scale=w["scale"].tolist(),
                coefficients=w["out.weight"][0].tolist(),
                bias=float(w["out.bias"][0]),
            )
        )
        + b"\n"
    )


def run(tapes, models, calibration, out, *, verify=False):
    data = build(tapes, models, calibration)
    if verify:
        if out.read_bytes() != data:
            raise ValueError("progress export changed")
    else:
        seal(out, data)
    return digest(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("tapes", "models", "calibration", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))
