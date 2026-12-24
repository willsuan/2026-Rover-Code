"""Portable numeric training result for offline, no-encoder gap review."""

from __future__ import annotations

from base64 import b64encode, b64decode
from pathlib import Path
from types import MappingProxyType
import argparse
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from .. import profile
from . import model

PATH = Path(__file__).with_name("camera-gap-1.json")
SELECTION = "69cdffff3f38a28a627a8e47c5e829c63566b4697d21060aed35696713c22e3a"
PROFILE = "82ba6d9494ef79d6c26586bac6401a8b77eba2872b8f63dbefc0d5a506c9f14c"


def encode(reader):
    return (
        canonical(
            dict(
                format="camera-gap-1",
                scope="synthetic",
                camera=profile.PROFILE,
                model=reader.key,
                selected=reader.method,
                weights={
                    k: b64encode(v.astype("<f8").tobytes()).decode("ascii")
                    for k, v in reader.weights.items()
                },
            )
        )
        + b"\n"
    )


def decode(raw):
    if digest(raw) != PROFILE:
        raise ValueError("different recovery profile")
    doc = parse(raw)
    values = {
        k: np.frombuffer(
            b64decode(doc["weights"][k], validate=True), dtype="<f8"
        ).reshape(dims)
        for k, dims in model.expected().items()
    }
    result = model.Model(MappingProxyType(values), doc["selected"], doc["model"])
    if encode(result) != raw or result.key != SELECTION:
        raise ValueError("incompatible recovery model")
    return result


def load():
    return decode(PATH.read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    reader = model.Model.load(args.model, expected_key=SELECTION)
    raw = encode(reader)
    decode(raw)
    if args.verify:
        if args.destination.read_bytes() != raw:
            raise ValueError("different export")
    else:
        seal(args.destination, raw)
    print(digest(raw))


if __name__ == "__main__":
    main()
