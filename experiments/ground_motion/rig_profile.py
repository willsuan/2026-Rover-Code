"""Export normal-only residual statistics for the stationary image diagnostic."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rover_replay.records import canonical, digest, parse, seal
from . import rig_check as rig, consensus


PATH = Path(__file__).with_name("stationary-rig-1.json")
PROFILE = "593255a5be60e619b7d6e221e1c3f2555f326d174a38a6c2544eb39469e513ef"


def code():
    return {m.__name__: digest(Path(m.__file__).read_bytes()) for m in (rig, consensus)}


def export(root):
    from . import consensus_run as run

    a, fit = run.read(root, "fit")
    b, normal = run.read(root, "calibration")
    run.distinct(a["rows"], b["rows"])
    model = run.fit(a["rows"])
    limits = run.calibrate(model, b["rows"])
    if b["fit"] != fit or model.data() != a["metric"] or limits != b["limits"]:
        raise ValueError("different calibration")
    return (
        canonical(
            dict(
                format="stationary-rig-1",
                scope="synthetic-horizontal",
                fit=fit,
                normal=normal,
                camera=rig.profile.PROFILE,
                code=code(),
                metric=model.data(),
                limits=limits,
            )
        )
        + b"\n"
    )


@dataclass(frozen=True)
class Reference:
    cuts: dict
    metric: consensus.Metric


def decode(raw):
    if digest(raw) != PROFILE:
        raise ValueError("different stationary diagnostic")
    doc = parse(raw)
    if (
        doc["format"] != "stationary-rig-1"
        or doc["code"] != code()
        or doc["camera"] != rig.profile.PROFILE
        or doc["scope"] != "synthetic-horizontal"
    ):
        raise ValueError("unsupported stationary diagnostic")
    cuts = {k: v["limit_px"] for k, v in doc["limits"].items()}
    metric = consensus.Metric(**{k: np.asarray(v) for k, v in doc["metric"].items()})
    return Reference(cuts, metric)


def load():
    return decode(PATH.read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    data = export(a.root)
    if a.verify:
        if data != a.out.read_bytes():
            raise ValueError("different stationary profile")
        decode(data)
    else:
        seal(a.out, data)
    print(digest(data))


if __name__ == "__main__":
    main()
