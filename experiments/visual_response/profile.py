"""Export the selected no-encoder response model with its exact reader contract."""

from __future__ import annotations
from pathlib import Path
from base64 import b64decode
from functools import lru_cache
import argparse
import numpy as np

from rover_replay.records import digest, parse, canonical, seal
from wheel_localization.export import encode
from visual_motion import profile as camera
from rover_dynamics import motion, observations
from response_study import predict as recurrent, kernels
from . import predict, features, response, window

PATH = Path(__file__).with_name("camera-response-1.json")
PROFILE = "db17b14218e941e69e16d7f061d8f7111cd969e97fd87f7f965a1fbdf7a4569a"


def reader():
    return {
        obj.__name__: digest(Path(obj.__file__).read_bytes())
        for obj in (
            predict,
            features,
            response,
            window,
            recurrent,
            kernels,
            motion,
            observations,
        )
    }


def document(net, choice):
    if net.kind != "recurrent" or len(net.key) != 64 or len(choice) != 64:
        raise ValueError("expected the selected recurrent model")
    return (
        canonical(
            dict(
                format="camera-response-1",
                scope="synthetic",
                kind=net.kind,
                reader=reader(),
                weights={k: encode(v) for k, v in net.weights.items()},
                model=net.key,
                choice=choice,
                block_ms=100,
                measurement="body-mean",
                layout="none",
                history=20,
                maximum=30,
                camera=camera.PROFILE,
            )
        )
        + b"\n"
    )


def decode(raw):
    if digest(raw) != PROFILE:
        raise ValueError("unexpected response profile")
    info = parse(raw)
    shape = predict.schema(info["kind"])
    arrays = {
        k: np.frombuffer(b64decode(data, validate=True), dtype="<f4").reshape(shape[k])
        for k, data in info["weights"].items()
    }
    net = predict.Model(info["kind"], arrays, info["model"])
    if document(net, info["choice"]) != raw:
        raise ValueError("incompatible response reader")
    return net


@lru_cache(maxsize=1)
def load():
    return decode(PATH.read_bytes())


def main():
    from . import evaluate

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("samples", "models", "choice", "destination"):
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    models, raw = evaluate.select(a.samples, a.models)
    spec = parse(raw)
    camera.load()
    if (
        raw != a.choice.read_bytes()
        or spec["selection"] != parse(camera.PATH.read_bytes())["selection"]
    ):
        raise ValueError("changed camera or response choice")
    data = document(models[spec["chosen"]], digest(raw))
    if a.verify:
        if a.destination.read_bytes() != data:
            raise ValueError("different response profile")
        decode(data)
    else:
        seal(a.destination, data)
    print(digest(data), len(data))


if __name__ == "__main__":
    main()
