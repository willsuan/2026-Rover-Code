"""Construct disjoint model inputs and paired camera presentations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ground_motion import corpus as C
from rover_replay.records import digest
from . import screen as S, render as R


def fingerprint():
    return {
        **C.code(),
        **{m.__name__: digest(Path(m.__file__).read_bytes()) for m in (R, S)},
        "dataset": digest(Path(__file__).read_bytes()),
    }


def join(groups):
    if not groups:
        raise ValueError("empty comparison")
    keys = {}
    names = set(groups[0].raw)
    for d in groups:
        if set(d.raw) != names or set(keys) & set(d.keys):
            raise ValueError("inconsistent or duplicate recording group")
        keys.update(d.keys)
    return C.Dataset(
        {k: np.concatenate([d.raw[k] for d in groups], 0) for k in sorted(names)},
        np.concatenate([d.truth for d in groups], 0),
        keys,
        *(
            tuple(item for d in groups for item in getattr(d, field))
            for field in ("identities", "photos", "conditions")
        ),
    )


def independent(*groups):
    C.separate(*groups)
    # A blind window has an empty exposure sequence shared by design.
    photos = [
        v
        for d in groups
        for k, v in zip(d.conditions, d.photos, strict=True)
        if k != "blind"
    ]
    if len(photos) != len(set(photos)):
        raise ValueError("duplicate camera recording")


def verify(plan, name, j, row, signals, pilot):
    case = R.draw(plan, name, j, pilot=pilot)
    if (
        row["index"] != j
        or row["original"] != case.index
        or row["kind"] != case.kind
        or row["appearance"] != case.condition
        or row["gaps"] != list(case.dropped)
        or sum(row["ground"].values()) != int((signals["ground"][:, 0] == 0).sum())
        or not np.array_equal(case.event().actions[::5], signals["raw"][:, :2])
    ):
        raise ValueError("wrong motion recording")
    if name == R.ORDINARY:
        if row["group"] != R.ORDINARY:
            raise ValueError("changed generalization split")
    else:
        group, style, _ = R.choice(plan, name, j)
        if row["group"] != group or row["variant"] != style:
            raise ValueError("wrong appearance or sampling group")
    for k in case.dropped:
        if any(
            signals[t][max(0, k - 1) : k + 1].any()
            for t in ("ground", "images", "quality")
        ):
            raise ValueError("evidence spans a gap")


@dataclass(frozen=True)
class Inputs:
    search: Path
    rendered: Path
    earlier: Path
    pilot: bool = False

    def load(self, name):
        plan, key = R.selected(self.search, name, self.pilot)
        items = R.repository(self.rendered, name, key, pilot=self.pilot)
        record = items.inventory()[1]
        ids = []
        pictures = []
        appearances = []
        obs = {}
        for j, (row, x) in enumerate(items.read()):
            verify(plan, name, j, row, x, self.pilot)
            ids.append(row["physics"])
            pictures.append(row["views"])
            appearances.append(row["appearance"])
            for k, v in x.items():
                obs.setdefault(k, []).append(v[:, [0, 1, 8]] if k == "raw" else v)
        arrays = {k: np.stack(v) for k, v in obs.items()}
        truth = arrays.pop("truth")
        data = C.Dataset(
            arrays,
            truth,
            {name: record},
            tuple(ids),
            tuple(pictures),
            tuple(appearances),
        )
        independent(data)
        return data

    def paired(self, part, *, extra=False):
        if part not in (*R.TUNE, *S.TEST) or (extra and part not in S.TEST):
            raise ValueError("invalid paired panel")
        names = (*R.VIEWS, *R.EXTRA) if extra else R.VIEWS
        views = []
        for name in names:
            d = self.load(f"{part}-{name}")
            if views:
                C.same(views[0], d)
                if d.photos == views[0].photos:
                    raise ValueError("reused camera observations")
            views.append(d)
        return views

    def training(self):
        base = C.load(self.earlier, R.G.TRAIN, pilot=self.pilot)
        previous = C.load(self.earlier, ("dev",), pilot=self.pilot)
        add = {k: join([self.load(f"{p}-{k}") for p in S.TRAIN]) for k in S.SETS}
        panels = self.paired("dev")
        independent(base, previous, *add.values(), panels[0])
        if add["hard"].conditions != add["random"].conditions:
            raise ValueError("unequal appearance budget")
        return base, previous, add, panels
