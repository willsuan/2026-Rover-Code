"""A single pinned numerical camera model and its nominal reference mounting."""

from __future__ import annotations
from base64 import b64decode
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import argparse
import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from stereo_quality.data import Stereo
from wheel_localization.export import encode
from . import evidence as E, fusion as F, geometry as G, online as R

PATH = Path(__file__).with_name("stereo-motion-1.json")
PROFILE = "87cfc382b3fd4ab709748848c9305066aa0a5cbab11cd63c21f18fac2c523644"


def numeric_doc(model, choice, mount):
    return (
        canonical(
            dict(
                format="stereo-motion-1",
                scope="synthetic",
                chosen=model.name,
                reader=model.key,
                local=R.local_identity(),
                selection=choice,
                layout=list(E.MODES),
                solvers=list(E.OPTICAL),
                tick_ms=20,
                block=5,
                history=E.CONTEXT,
                camera=asdict(mount.calibration),
                body_from_optical=mount.body_from_optical.tolist(),
                usable_rows=mount.usable_rows,
                weights={k: encode(x) for k, x in model.weights.items()},
            )
        )
        + b"\n"
    )


def decode(raw):
    if digest(raw) != PROFILE:
        raise ValueError("unexpected camera profile")
    doc = parse(raw)
    kind = doc["chosen"]
    if kind != F.PRIMARY or doc["local"] != R.local_identity():
        raise ValueError("camera profile incompatible")
    shape = F.schema(kind)
    weights = {
        k: np.frombuffer(b64decode(v, validate=True), dtype="<f4").reshape(shape[k])
        for k, v in doc["weights"].items()
    }
    m = F.Model(kind, weights, doc["reader"])
    mount = G.Mount(
        Stereo(**doc["camera"]), np.array(doc["body_from_optical"]), doc["usable_rows"]
    )
    mount.body_from_optical.flags.writeable = False
    if numeric_doc(m, doc["selection"], mount) != raw:
        raise ValueError("incompatible camera inputs")
    return m, mount


@lru_cache(maxsize=1)
def load():
    return decode(PATH.read_bytes())


def main():
    from . import scene, evaluate

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "weights", "choice", "destination"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    models, _, choice = evaluate.selection(a.root, a.prior, a.weights)
    if choice != a.choice.read_bytes() or parse(choice)["chosen"] != F.PRIMARY:
        raise ValueError("different selection")
    raw = numeric_doc(models.models[F.PRIMARY], digest(choice), scene.MOUNT)
    if a.verify:
        if a.destination.read_bytes() != raw:
            raise ValueError("unmatched camera profile")
        decode(raw)
    else:
        seal(a.destination, raw)
    print(digest(raw), len(raw))


if __name__ == "__main__":
    main()
