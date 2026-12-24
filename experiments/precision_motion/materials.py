"""Fit, development and calibration draws, including known repeated views."""

from dataclasses import replace
import numpy as np
from keyframe_motion import cases as K

EARLY = (*K.TRAIN, *K.TUNE)
ADDED = tuple("extra-" + name for name in EARLY)
TRAIN = (*K.TRAIN, *ADDED[:4])
DEV = ("dev", "extra-dev")
CAL = ("cal", "extra-cal")


def changed(case, seed):
    rng = np.random.default_rng([seed, case.index, 133])
    m = case.optical.mount
    mount = replace(
        m,
        roll=m.roll + rng.uniform(-0.015, 0.015),
        pitch=m.pitch + rng.uniform(-0.045, 0.045),
        vertical_m=m.vertical_m + rng.uniform(-0.06, 0.06),
    )
    return replace(case, optical=replace(case.optical, mount=mount))


def supplement(search, name, pilot):
    i = ADDED.index(name)
    part = EARLY[i]
    seed = 742201 + i + 100 * int(pilot)
    n = 4 if pilot else (256 if part in K.TRAIN else 384)
    rows = []
    for j in range(n):
        rows.append(K.Example(K.S.draw(seed, "test", j), "ordinary", "normal"))
    for j in range(n):
        case = K.S.draw(seed + 20, "compound", j)
        rows.append(K.Example(changed(case, seed + 20), "offset", "changed"))
    plan, key = K.old.selected(
        search, part + ("-hard" if i < 4 else "-normal"), pilot, full=True
    )
    for item in plan["examples"]["hard"]:
        c = K.new_motion(plan["seed"], item["original"], "gap")
        rows.append(K.Example(c, "hard", "gap", item["physics"]))
    return rows, key
