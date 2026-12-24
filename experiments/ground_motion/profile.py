"""Two frozen experimental motion readers, with separate synthetic calibration."""

from __future__ import annotations
import argparse
from base64 import b64decode
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from rover_replay import local_motion
from rover_replay.records import parse, digest, canonical, seal
from visual_motion import profile as stereo
from wheel_localization.export import encode

from . import inputs, model, observer, plane, online


PATH = Path(__file__).with_name("ground-motion-1.json")
PROFILE = "f7a567f4fffcc80b997b0c14156ed678690fd472d738ef611abfcbfe739d58aa"
STEPS = 50


def code():
    return {
        k.__name__: digest(Path(k.__file__).read_bytes())
        for k in (inputs, model, observer, plane, online)
    }


def package(root, models, selection):
    from . import corpus, evaluate

    earlier, estimators, choice = evaluate.suite(root, models, False)
    if choice != selection.read_bytes():
        raise ValueError("ground selection changed")
    cal = corpus.load(root, ("calibration",))
    corpus.separate(*earlier, cal)
    if cal.truth.shape[1] != STEPS:
        raise ValueError("wrong calibration duration")
    cuts = {k: evaluate.fit(v) for k, v in evaluate.compare(cal, estimators)[2].items()}
    weights = {
        k: {name: encode(w) for name, w in net.weights.items()}
        for k, net in estimators.items()
    }
    return (
        canonical(
            dict(
                format="ground-motion-1",
                scope="synthetic",
                models={k: m.key for k, m in estimators.items()},
                chosen=parse(choice)["chosen"],
                duration=STEPS,
                assumption=asdict(plane.Assumption()),
                tick_ms=20,
                block=5,
                sensors=dict(stereo=stereo.PROFILE, local=local_motion.PROFILE),
                code=code(),
                selection=digest(choice),
                calibration=cal.keys["calibration"],
                limits=cuts,
                weights=weights,
            )
        )
        + b"\n"
    )


@dataclass(frozen=True)
class Suite:
    chosen: str
    models: dict
    limits: dict


def decode(raw):
    if digest(raw) != PROFILE:
        raise ValueError("unexpected ground motion profile")
    doc = parse(raw)
    if (
        doc["format"] != "ground-motion-1"
        or doc["scope"] != "synthetic"
        or doc["sensors"] != dict(stereo=stereo.PROFILE, local=local_motion.PROFILE)
        or doc["code"] != code()
        or doc["duration"] != STEPS
        or doc["assumption"] != asdict(plane.Assumption())
        or doc["tick_ms"] != 20
        or doc["block"] != 5
        or doc["chosen"] not in inputs.MODES
    ):
        raise ValueError("different observation pipeline")
    networks = {}
    for mode in inputs.MODES:
        dims = model.shapes(mode)
        w = {
            k: np.frombuffer(b64decode(blob, validate=True), "<f4").reshape(dims[k])
            for k, blob in doc["weights"][mode].items()
        }
        networks[mode] = model.Model(mode, w, doc["models"][mode])
    return Suite(doc["chosen"], networks, doc["limits"])


def load():
    return decode(PATH.read_bytes())


def uncertainty(limits, observed):
    """Match the 5 s endpoint diagnostic, declining all other durations."""
    if len(observed) != STEPS:
        return None
    available = np.array([x.available for x in observed])
    absent = ~available.any(axis=1)
    ground = np.array([x.ground for x in observed])
    mean = float(ground[:, 18].sum() / max(float(ground[:, 0].sum()), 1.0))
    key = "loss" if absent.mean() >= 0.1 else "coherent" if mean > 0.55 else "other"
    total = 0.1 * float(np.sum([x.estimated_error_mps for x in observed]))
    if not np.isfinite(total) or total <= 0:
        raise ValueError("invalid observed scale")

    def scaled(group):
        cut = group["cut"]
        return None if cut is None else total * cut

    return dict(
        scope="synthetic-calibration",
        intervals=STEPS,
        group=key,
        missing=int(absent.sum()),
        scale_m=total,
        fixed_m=limits["fixed"]["cut"],
        pooled_m=scaled(limits["pooled"]),
        conditional_m=scaled(limits["bins"][key]),
        calibration_count=limits["bins"][key]["n"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "models", "selection", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    data = package(a.root, a.models, a.selection)
    if a.verify:
        if data != a.out.read_bytes():
            raise ValueError("ground profiles differ")
        decode(data)
    else:
        seal(a.out, data)
    print(digest(data), len(data))


if __name__ == "__main__":
    main()
