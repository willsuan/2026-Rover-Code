"""Fixed experiment arms and checkpoint scoring. No dependency on the trainer."""

from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
from rover_replay.records import parse, canonical, digest
from ground_motion import model as M, inputs as I
from . import dataset as D

ARMS = ("random", "hard", "tail")
SEEDS = (356044, 356045, 356046)
NAMES = tuple(f"{k}-{a}" for k in I.MODES for a in ARMS)


@dataclass(frozen=True)
class Recipe:
    seed: int
    epochs: int = 48
    batch: int = 96
    rate: float = 0.003
    worst_fraction: float = 0.20
    extra_weight: float = 0.30

    @classmethod
    def make(cls, seed, pilot):
        if seed not in SEEDS:
            raise ValueError("initialization outside experiment")
        return cls(seed, epochs=3, batch=5) if pilot else cls(seed)


def source(arm):
    if arm not in ARMS:
        raise ValueError("unknown training strategy")
    return "random" if arm == "random" else "hard"


def metric(x):
    if x.ndim != 1 or len(x) == 0 or not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("invalid endpoint errors")
    avg = float(x.mean())
    p95 = float(np.percentile(x, 95))
    return dict(mean=avg, p95=p95, cost=avg + 0.25 * p95)


def score(errors, base, paired):
    if (
        type(base) is not int
        or base < 1
        or type(paired) is not int
        or paired < 2
        or paired % 2
        or errors.shape != (base + len(D.R.VIEWS) * paired,)
        or not np.isfinite(errors).all()
        or (errors < 0).any()
    ):
        raise ValueError("must supply matched development panel")
    common = metric(errors[:base])
    by_drive = errors[base:].reshape(len(D.R.VIEWS), paired).mean(0)
    rare = metric(by_drive)
    uniform, selected = np.split(by_drive, 2)
    return dict(
        base=common,
        challenge=rare,
        random=float(uniform.mean()),
        hard=float(selected.mean()),
        objective=0.5 * (common["cost"] + rare["cost"]),
    )


def identity():
    from visual_motion import evidence

    return {
        **D.fingerprint(),
        "protocol": digest(Path(__file__).read_bytes()),
        "model": digest(Path(M.__file__).read_bytes()),
        "architecture": digest(Path(M.__file__).with_name("train.py").read_bytes()),
        "loss": digest(Path(evidence.__file__).with_name("train.py").read_bytes()),
        "fit": digest(Path(__file__).with_name("fit.py").read_bytes()),
    }


def location(out, arm, seed):
    source(arm)
    if seed not in SEEDS:
        raise ValueError("wrong initial seed")
    return out / arm / str(seed)


def load(root, mode, arm, seed, *, pilot, keys):
    folder = location(root, arm, seed)
    net = M.Model.load(folder, mode, pilot=pilot, inputs=keys)
    doc = parse((folder / mode / "model.json").read_bytes())
    history = (folder / mode / "epochs.json").read_bytes()
    rows = parse(history)
    recipe = Recipe.make(seed, pilot)
    if (
        doc["experiment"] != "slip-recovery-1"
        or doc["code"] != identity()
        or doc["recipe"] != asdict(recipe)
        or doc["arm"] != arm
        or doc["source"] != source(arm)
        or len(rows) != recipe.epochs
        or [r["epoch"] for r in rows] != list(range(1, recipe.epochs + 1))
        or history != canonical(rows) + b"\n"
        or doc["best"] != min(rows, key=lambda r: r["objective"])
        or not 0 <= doc["delta"] < 3.0e-5
    ):
        raise ValueError("different slip experiment")
    return net, doc["best"]
