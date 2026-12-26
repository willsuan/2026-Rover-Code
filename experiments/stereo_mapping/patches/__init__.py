"""Retrospective sparse photometric checks of independently predicted disparities."""

from pathlib import Path

from rover_replay.records import digest
from .. import synthetic

METHODS = ("single", "fused", "median", "affine", "procedural", "patch")
RANKINGS = ("weight", "texture", "brightness", "procedural", "patch")
SUBSETS = ("main", "strict")


def identity():
    directory = Path(__file__).parent
    files = (
        "__init__.py",
        "PROTOCOL.md",
        "match.py",
        "model.py",
        "fit.py",
        "inference.py",
        "../train.py",
        "../cpu/predict.py",
        "../completion/compare.py",
    )
    return dict(
        base=synthetic.identity(),
        patch={name: digest((directory / name).read_bytes()) for name in files},
    )
