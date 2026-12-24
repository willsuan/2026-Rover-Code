"""Archive matched courses, evidence and applied decisions in small blocks."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from corridor_study import choice, models, panel
from progress_study import flights
from rover_replay import local_motion, rate_stream, geometry
from rover_replay.records import digest, natural, parse
from study_io import driving, blocks
from trajectory_study.route import MOVING, LENGTH, INTERVALS
from wheel_localization import signals

from . import observer as O, simulate as F

SEED = 901763
SIZES = {"test": 384, "lag": 256, "higher": 256, "combined": 512, "changed": 256}
FIELDS = ("evidence", "feedback")


def spec(family, part, n, chunk, seed, assets, settings):
    if family not in F.FAMILIES or part not in SIZES:
        raise ValueError("feedback condition")
    variables = panel.spec("test", 1, chunk, seed, assets, settings)
    code = driving.sources()
    for mod in (flights, local_motion, rate_stream, geometry, signals, F, O):
        code[mod.__name__] = digest(Path(mod.__file__).read_bytes())
    code["collector"] = digest(Path(__file__).read_bytes())
    return dict(
        variables,
        format="tracking-feedback-1",
        part=part,
        family=family,
        groups=natural(n, 1, SIZES[part]),
        arms=list(O.ARMS),
        profile=local_motion.PROFILE,
        code=code,
    )


def validate(raw, n):
    fields = dict(evidence=(LENGTH, signals.COLUMNS), feedback=(MOVING // INTERVALS, 3))
    for k, dims in fields.items():
        x = raw[k]
        if (
            x.shape != (n, len(O.ARMS), *dims)
            or not np.isfinite(x).all()
            or x.dtype != np.dtype("f4" if k == "evidence" else "f8")
        ):
            raise ValueError("invalid feedback array " + k)
    driving.validate({k: v for k, v in raw.items() if k not in fields}, n, O.ARMS)


def case(recipe, bank, index):
    seed, part, family = recipe["seed"], recipe["part"], recipe["family"]
    c = flights.course(seed, part, index)
    session = f"rates-{seed}-{part}-{index}"
    departure = F.survey(c, bank, family, session)
    samples = O.noise(seed, index, F.TICKS)
    records = []

    def attempt(k):
        trial = F.evaluate(c, departure, family, k, bank, session, samples)
        records.append((trial.evidence, trial.decisions))
        return trial.run

    info, data = driving.collect(c, index, O.ARMS, attempt)
    data.update({k: np.stack([a[j] for a in records]) for j, k in enumerate(FIELDS)})
    return info, data


def source(root, family, part):
    if part not in SIZES or family not in F.FAMILIES:
        raise ValueError("feedback partition")
    folder = root / family / part
    doc = parse((folder / "recipe.json").read_bytes())
    cfg = choice.Settings(**doc["settings"])
    expected = spec(
        family, part, doc["groups"], doc["chunk"], doc["seed"], doc["models"], cfg
    )
    return blocks.Archive(folder, expected, validate)


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "wheels", "response", "surfaces", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("family", choices=F.FAMILIES)
    p.add_argument("parts", choices=SIZES, nargs="+")
    p.add_argument("--count", type=int)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--portable", action="store_true")
    a = p.parse_args()
    bank = models.Suite.load(
        a.prior, a.wheels, a.response, a.surfaces, native=not a.portable
    )
    for part in a.parts:
        n = a.count if a.count is not None else SIZES[part]
        r = spec(a.family, part, n, a.chunk, a.seed, bank.identities, bank.settings)
        store = blocks.Archive(a.out / a.family / part, r, validate)
        key = store.publish(
            lambda i: case(r, bank, i),
            verify=a.verify,
            progress=lambda k, s: print(
                f"{a.family} {part} {k}/{n} in {s:.2f}s", flush=True
            ),
        )
        print(a.family, part, key, flush=True)


if __name__ == "__main__":
    main()
