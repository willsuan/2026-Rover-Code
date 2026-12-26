"""Evaluation-only simulations and source histories. No hidden states enter registration."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
from optical_release import trial as O
from release_mixture import trial as prior
from release_reference import fixture as marks_source, rays
from table_witness import fixture as bench, measure
from witness_layout import fixture as placement
from rover_replay.records import canonical, digest, natural
from servo_witness import fixture as F, trial as S
from . import evidence as E, rank

SIZES = dict(fit=224, development=96, matched=192, appearance=128, negative=72)
PILOT_SIZES = dict(fit=32, development=16, matched=16, appearance=16, negative=12)
TRAINING = ("fit", "development")
TEST = ("matched", "appearance", "negative")
START = 1298100000
PILOT = 1298120000


def scene(part, index, pilot):
    sizes = PILOT_SIZES if pilot else SIZES
    natural(index, 0, sizes[part] - 1)
    style = "matched" if part in TRAINING else part
    seed = (PILOT if pilot else START) + list(SIZES).index(part) * 1000 + index
    return replace(O.T.fixture(style, index, False), seed=seed)


def code(*modules):
    return {m.__name__: digest(Path(m.__file__).read_bytes()) for m in modules}


def recipe(folder, b, part, pilot):
    sizes = PILOT_SIZES if pilot else SIZES
    base = "matched" if part in TRAINING else part
    return dict(
        scope="synthetic",
        approval=False,
        pilot=pilot,
        part=part,
        groups=sizes[part],
        chunk=4 if pilot else 8,
        first=scene(part, 0, pilot).seed,
        previous=S.repository(folder, base, b, pilot).key,
        sources=code(
            E, rank, F, S, rays, bench, prior, placement, marks_source, measure
        ),
        generator=digest(Path(__file__).read_bytes()),
    )


def before_cloud(views):
    spec, _, depth = views
    return E.clouds(spec["cameras"], depth, 9)


def fingerprint(depth):
    return digest(depth.astype("<f4", copy=False).tobytes())


def angle(seed):
    rng = np.random.default_rng([seed, 782899])
    return float(rng.choice([-1, 1]) * rng.uniform(0.005, 0.020))


def training(part, index, b, pilot):
    if part not in TRAINING:
        raise ValueError("training partition required")
    item = scene(part, index, pilot)
    plan, choice, views = O.approach(item, b)
    a = angle(item.seed)
    row = dict(
        index=index,
        plan_sha256=digest(canonical(plan)),
        angle_rad=a,
        fixed=None,
        moved=None,
        images=None,
    )
    if not choice:
        return row
    run, _ = F.launch(item, choice)
    observation = prior.follow(run, item.seed)
    if len(observation.window) != 5:
        return row
    eyes = views[0]["cameras"]
    change = F.rotation(a)
    old = before_cloud(views)
    images = dict(before=fingerprint(views[2]))
    for key, actual in (
        ("fixed", eyes),
        ("moved", [bench.shift(c, change) for c in eyes]),
    ):
        z = rays.expose(run.sim, observation.window, actual, item.seed, item.style)
        images[key] = fingerprint(z)
        row[key] = E.describe(old, E.clouds(eyes, z, 5), change)
    row["images"] = images
    return row


def shifted_barriers(sim, window, yaw):
    """Relocate only the sensing copies of fixed boxes after the transfer."""
    rot = np.eye(3)
    rot[:2, :2] = measure.Change(yaw_rad=yaw).rotation()
    blocks = [
        j
        for j in range(sim.model.ngeom)
        if (sim.model.geom(j).name or "").startswith("barrier_")
    ]
    changed = []
    for ms, snapshot in window:
        new = copy(snapshot)
        for i in blocks:
            new.geom_xpos[i] = rot @ snapshot.geom_xpos[i]
            new.geom_xmat[i] = (rot @ snapshot.geom_xmat[i].reshape(3, 3)).ravel()
        changed.append((ms, new))
    return tuple(changed), blocks


@dataclass(frozen=True)
class ExtraView:
    exposure: F.Exposure
    window: tuple
    cameras: list
    ids: list


def relocate(item, sim, obs, cameras, centers, moved):
    """Regenerate both sensing channels including any changed occlusions."""
    angle = F.LARGE if moved else -F.LARGE
    window, blocks = shifted_barriers(sim, obs.window, angle)
    eyes = [bench.shift(c, F.rotation(F.LARGE)) for c in cameras] if moved else cameras
    marks = placement.locations(item.seed, "nominal", centers)
    if not moved:
        marks = F.rotate_marks(marks, -F.LARGE)
    depth = rays.expose(sim, window, eyes, item.seed, item.style)
    images = [
        marks_source.render(
            c, item.seed, marks, i, marks_source.layer(sim, window[-1][1], c)
        )[0]
        for i, c in enumerate(eyes)
    ]
    return ExtraView(F.Exposure(depth, images), window, eyes, blocks)
