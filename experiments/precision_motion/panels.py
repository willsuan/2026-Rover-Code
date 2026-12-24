"""Construct the matched synthetic comparisons before estimating any poses."""

from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import mujoco
import numpy as np

from keyframe_motion import cases
from rover_dynamics import episodes
from rover_replay.records import digest
from slip_recovery import screen
from visual_motion import scene

SEEDS = (741251, 741259, 741263, 741269)
PILOT = (741271, 741281, 741283, 741287)
CORE = cases.CORE
EXTRA = ("raised", "lowered", "pitch", "blind")
VIEWS = (*CORE, "gap", *EXTRA)
ORDINARY = tuple(f"ordinary{i}" for i in range(3))
TEST = tuple(f"test{i}-{view}" for i in range(3) for view in VIEWS) + ORDINARY


def population(root, block, pilot):
    if type(block) is not int or not 0 <= block < 3 or type(pilot) is not bool:
        raise ValueError("search block")
    seed = (PILOT if pilot else SEEDS)[block]
    count, take = (16, 2) if pilot else (4096, 128)
    path = root / str(block)
    cfg, chunks, key = episodes.inventory(path, "compound")
    files = ("scene.py", "run.py", "episodes.py", "snapshot.py", "placeholder.json")
    if (
        cfg["episodes"] != count
        or cfg["seed"] != seed
        or cfg["chunk"] != 64
        or cfg["numpy"] != np.__version__
        or cfg["simulator"] != mujoco.mj_versionString()
        or cfg["generator"]
        != {f: digest(Path(episodes.__file__).with_name(f).read_bytes()) for f in files}
    ):
        raise ValueError("mismatched physics sample")
    identities = []
    labels = []
    for chunk in chunks:
        x = episodes.load_chunk(path, chunk)
        identities.extend(screen.identify(x, j) for j in range(chunk["count"]))
        labels.append(np.stack(screen.labels(x)))
    if len(set(identities)) != count or len(identities) != count:
        raise ValueError("duplicate or missing physics")
    order = screen.rank(*np.concatenate(labels, axis=1), n=take, seed=seed)
    return (
        seed,
        key,
        {g: tuple((j, identities[j]) for j in indices) for g, indices in order.items()},
    )


def optics(c, view):
    """Perturb only the renderer, never the reader's nominal calibration."""
    if view not in EXTRA[:-1]:
        raise ValueError("mount variant")
    m = c.optical.mount
    if view == "pitch":
        m = replace(m, pitch=m.pitch + 0.04)
    else:
        m = replace(
            m, vertical_m=m.vertical_m + (0.050 if view == "raised" else -0.035)
        )
    return replace(c, optical=replace(c.optical, mount=m))


def example(seed, j, view, group, identity):
    if view not in VIEWS or group not in screen.SETS:
        raise ValueError("unknown appearance")
    if view in EXTRA[:-1]:
        c = optics(cases.new_motion(seed, j, "normal"), view)
    else:
        c = cases.new_motion(seed, j, view)
    return cases.Example(c, group, view, identity)


def held(root, name, pilot=False):
    if name not in TEST or type(pilot) is not bool:
        raise ValueError("unknown precision comparison")
    if name in ORDINARY:
        n = 2 if pilot else 256
        start = ORDINARY.index(name) * n
        seed = (PILOT if pilot else SEEDS)[-1]
        return [
            cases.Example(scene.draw(seed, "test", j), "ordinary", "normal")
            for j in range(start, start + n)
        ], None
    section, view = name.split("-")
    seed, key, plan = population(root, int(section[-1]), pilot)
    rows = []
    for group in screen.SETS:
        group_rows = plan[group]
        if view in EXTRA:
            group_rows = group_rows[: len(group_rows) // 2]
        rows.extend(example(seed, j, view, group, k) for j, k in group_rows)
    return rows, key
