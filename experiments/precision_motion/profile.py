"""Pinned numerical parameters for reviewing closed recordings, without a training runtime."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import argparse

from rover_replay.records import canonical, digest, parse, seal

from . import model, radius


SELECTION = "64b72ef5b7e085244d1fcaff08829d501c30d9b5154d1b13a9ea7e5a24da67f1"
POSE = "c768c6e21c769cf67d44f542f6bdcd098170b2aa143b8138463cab25e67a3e9e"
SCALE = "85e6434b0a4739f30d333dce7166377d77e8fa2bce2b056bd7c62cf149e79131"
CALIBRATION = "e202a7f7b07b2346a1e8259cfa4b390dec1be3c420a2d222ce3fc40073d2cf8c"
FIT = "67299b93f7c310f7886096a3eb85016bbf4f8151f09da40649be408182d8d74c"
ROOT = Path(__file__).with_name("parameters")


@dataclass(frozen=True)
class Release:
    reader: model.Model
    diagnostic: radius.Scale
    fixed: float
    elapsed: float
    recurrent: float


def _checked(raw, key):
    if digest(raw) != key:
        raise ValueError("different precision release data")
    return parse(raw)


def decode(pose, scale, calibration):
    reader = model.decode(pose, POSE)
    diagnostic = radius.decode(scale, SCALE)
    record = _checked(calibration, CALIBRATION)
    if (
        record["format"] != "precision-calibration-1"
        or record["scope"] != "synthetic"
        or record["pilot"] is not False
        or record["fit"] != FIT
        or reader.recipe.name != "stacked"
    ):
        raise ValueError("different precision release design")
    return Release(reader, diagnostic, **record["factors"])


def load():
    return decode(
        *((ROOT / f"{k}.json").read_bytes() for k in ("pose", "scale", "calibration"))
    )


def publish(models, scales, dest, *, verify=False):
    """Admit only the pinned initial fit and its independently repeated calibration."""
    choice = _checked((models / "selection.json").read_bytes(), SELECTION)
    fit = _checked((scales / "fit.json").read_bytes(), FIT)
    name = choice["choice"]
    if (
        choice["pilot"] is not False
        or name != "stacked"
        or choice["candidates"][name]["model"] != POSE
        or fit["selection"] != SELECTION
        or fit["scale"] != SCALE
    ):
        raise ValueError("unexpected precision selection")
    files = dict(
        pose=(models / name / "model.json").read_bytes(),
        scale=(scales / "scale.json").read_bytes(),
        calibration=(scales / "calibration.json").read_bytes(),
    )
    decode(**files)
    for key, data in files.items():
        path = dest / f"{key}.json"
        if verify:
            if path.read_bytes() != data:
                raise ValueError("different precision parameters")
        else:
            seal(path, data)
    return digest(canonical({k: digest(v) for k, v in files.items()}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("scales", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--verify", action="store_true")
    print(publish(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
