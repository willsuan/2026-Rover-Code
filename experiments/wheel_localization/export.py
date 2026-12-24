"""Export one small temporal reader without a tensor framework or pickle."""

from __future__ import annotations
import argparse
from base64 import b64encode
from pathlib import Path

from rover_replay.records import canonical, digest, seal

from . import signals as S, features as F, model as M


def encode(value):
    return b64encode(value.astype("<f4", copy=False).tobytes(order="C")).decode("ascii")


def package(model):
    if model.name != "mixed" or len(model.key) != 64:
        raise ValueError("expected the fitted mixed observer")
    return (
        canonical(
            dict(
                format="local-motion-1",
                scope="synthetic",
                reader=model.key,
                encoders=S.VISIBLE,
                nominal_m=[S.RADIUS, S.TRACK],
                tick_ms=round(1000 * S.DT / S.BLOCK),
                samples=S.BLOCK,
                fir=encode(S.PRIOR),
                dilations=F.DILATIONS,
                weights={k: encode(v) for k, v in model.weights.items()},
            )
        )
        + b"\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    raw = package(M.Model.load(a.models, "mixed"))
    if a.verify:
        if a.destination.read_bytes() != raw:
            raise ValueError("reader mismatch")
    else:
        seal(a.destination, raw)
    print(digest(raw), len(raw))


if __name__ == "__main__":
    main()
