"""Load only the immutable, synthetic experiment readers shipped here."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from near_surface import landing
from rover_replay.records import digest, parse
from . import calibrate, rays

ROOT = Path(__file__).with_name("models")
KEY = "c78e250c071912bb790106d0148fc074e804f76a5b118ce1ce877b2e69b0a4c2"


@dataclass(frozen=True)
class Bundle:
    readers: tuple
    model: rays.Model
    limits: dict


def load(folder=ROOT):
    raw = (folder / "index.json").read_bytes()
    if digest(raw) != KEY:
        raise ValueError("different synthetic reader index")
    for name, expected in parse(raw).items():
        if digest((folder / name).read_bytes()) != expected:
            raise ValueError("different synthetic reader " + name)
    readers = landing.readers(
        SimpleNamespace(
            head=folder / "head",
            surface=folder / "surface",
            prior=folder / "low-pair",
            calibration=folder / "low-threshold.json",
            weights=folder / "surface-readers",
            threshold=folder / "surface-threshold.json",
        )
    )
    kernel = rays.Model.load(folder / "kernel.json")
    limits, _ = calibrate.load(folder / "motion.json", kernel)
    return Bundle(readers, kernel, limits)
