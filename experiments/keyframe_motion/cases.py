"""Independent motion draws and matched optical variants for sparse tracking."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np
from ground_motion import generate as ground
from rover_dynamics import episodes as E
from rover_replay.records import digest, natural
from slip_recovery import render as old, screen
from visual_motion import scene as S

SEEDS = (631133, 631151, 631157)
PILOTS = (631193, 631201, 631219)
CORE = ("normal", "bands", "dust", "soft")
EXTRA = ("gap", "blind", "raised")
TRAIN = tuple(f"train{i}" for i in range(4))
TUNE = ("dev", "cal")
TEST = tuple(f"test{i}-{name}" for i in range(2) for name in (*CORE, *EXTRA))
NAMES = (*TRAIN, *TUNE, *TEST, "ordinary")


@dataclass(frozen=True)
class Example:
    case: S.Case
    group: str
    appearance: str
    physics: str | None = None


def plan(directory, part, pilot):
    block = directory / str(part)
    seed = (PILOTS if pilot else SEEDS)[part]
    cfg, chunks, id_ = E.inventory(block, "compound")
    count, take = (16, 2) if pilot else (4096, 128)
    if (
        cfg["episodes"] != count
        or cfg["seed"] != seed
        or cfg["chunk"] != 64
        or cfg["numpy"] != np.__version__
        or cfg["simulator"] != mujoco.mj_versionString()
        or any(
            digest(Path(E.__file__).with_name(f).read_bytes()) != k
            for f, k in cfg["generator"].items()
        )
    ):
        raise ValueError("different search settings")
    ids = []
    labels = []
    for chunk in chunks:
        x = E.load_chunk(block, chunk)
        labels.append(np.stack(screen.labels(x)))
        ids.extend(screen.identify(x, i) for i in range(chunk["count"]))
    if len(set(ids)) != count:
        raise ValueError("nonunique simulations")
    d, t = np.concatenate(labels, axis=1)
    groups = screen.rank(d, t, n=take, seed=seed)
    return seed, id_, {k: [(i, ids[i]) for i in g] for k, g in groups.items()}


def new_motion(seed, index, style):
    source = style if style in ("bands", "dust", "soft", "gap", "blind") else "compound"
    c = S.draw(seed + 40000, source, index)
    m = c.optical.mount
    if style == "raised":
        m = replace(m, vertical_m=m.vertical_m + 0.050)
    return replace(c, seed=seed, optical=replace(c.optical, mount=m))


def draw_earlier(source, name, pilot):
    # Identical mixed and targeted draws to the earlier selected dual model.
    training = name in TRAIN
    region = "fit" + name[-1] if training else "calibration" if name == "cal" else "dev"
    total = (6 if training else 4) if pilot else ground.SIZES[region]
    seed = ground.PILOT if pilot else ground.SEED
    records = []
    for i in range(total):
        c = ground.draw(seed, region, i)
        records.append(Example(c, "mixed", c.condition))
    selection, key = old.selected(
        source, name + "-hard" if training else name + "-normal", pilot, full=True
    )
    for style in ("hard",) if training else CORE:
        part = name + "-" + style
        n = selection["count"] * (1 if training else 2)
        for i in range(n):
            group, view, item = old.choice(selection, part, i)
            c = old.draw(selection, part, i, pilot=pilot)
            records.append(Example(c, group, view, item["physics"]))
    return records, key


def examples(source, pool, name, pilot):
    if name in (*TRAIN, *TUNE):
        return draw_earlier(source, name, pilot)
    if name == "ordinary":
        seed = (PILOTS if pilot else SEEDS)[2]
        return [
            Example(S.draw(seed, "test", i), "ordinary", "normal")
            for i in range(6 if pilot else 512)
        ], None
    if name not in TEST:
        raise ValueError("unknown tracking cohort")
    section, view = name.split("-")
    part = natural(int(section[-1]), 0, 1)
    seed, key, plan_ = plan(pool, part, pilot)
    items = []
    for group in screen.SETS:
        count = len(plan_[group])
        if view in ("raised", "blind"):
            count //= 2
        for index, id_ in plan_[group][:count]:
            items.append(Example(new_motion(seed, index, view), group, view, id_))
    return items, key
