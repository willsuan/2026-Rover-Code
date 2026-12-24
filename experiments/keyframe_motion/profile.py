"""Versioned release for the passive reader. No simulator or ML dependency."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import argparse

from rover_replay.records import canonical, digest, parse
from visual_motion import profile as rig
from . import design, edges, model, online, quality

PATH = Path(__file__).with_name("keyframe-reading-1.json")
PROFILE = "7224d3b7e3c3952b6567ec1996f9cabedf32aee17064b75faeb6d0c967952a4d"


@dataclass(frozen=True)
class Release:
    reader: model.Model
    diagnostic: quality.Diagnostic
    name: str
    selection: str
    calibration: str


def encode(x):
    reader = model.encode(x.reader)
    return (
        canonical(
            dict(
                format="keyframe-reading-1",
                scope="synthetic",
                period_ms=100,
                camera_period_ms=200,
                usable_rows=rig.load()[1].usable_rows,
                rig=rig.PROFILE,
                code={
                    k.__name__: digest(Path(k.__file__).read_bytes())
                    for k in (design, edges, model, online, quality)
                },
                name=x.name,
                selection=x.selection,
                calibration=x.calibration,
                numeric=digest(reader),
                filter=parse(reader),
                fields=list(quality.FIELDS),
                diagnostic=asdict(x.diagnostic),
            )
        )
        + b"\n"
    )


def decode(raw):
    if digest(raw) != PROFILE:
        raise ValueError("different keyframe release")
    x = parse(raw)
    m = model.decode(canonical(x["filter"]) + b"\n", x["numeric"])
    p = x["diagnostic"]
    q = quality.Diagnostic(
        tuple(p["center"]),
        tuple(p["scale"]),
        tuple(p["weights"]),
        p["intercept"],
        p["fixed_m"],
        p["multiplier"],
    )
    result = Release(m, q, x["name"], x["selection"], x["calibration"])
    if encode(result) != raw:
        raise ValueError("incompatible keyframe runtime")
    return result


def load():
    return decode(PATH.read_bytes())


def main():
    from . import calibrate, cohort

    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("search", "pool", "data", "folder", "destination"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    source = cohort.Source(args.search, args.pool, args.data)
    key, q, (name, readers, selection), _ = calibrate.read(source, args.folder)
    raw = encode(Release(readers[name], q, name, selection, key))
    decode(raw)
    print(cohort.save(args.destination, raw, args.verify))


if __name__ == "__main__":
    main()
