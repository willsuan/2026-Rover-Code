"""Rejoin camera measurements by physical identity. Hold out the scores and labels."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from itertools import repeat

import numpy as np

from keyframe_motion import cohort as previous, edges as E
from rover_replay.records import digest
from . import capture as C, materials as M, panels as P

MIXED = ("hard", "random", "mixed", "ordinary", "offset", "outage")
TEST = ("hard", "random", "ordinary")
SENSORS = ("pose", "body", "delivered", *E.Edges.__annotations__, *C.EXTRA)


def match(row, sample, i):
    if (
        row["index"] != i
        or row["group"] != sample.group
        or row["appearance"] != sample.appearance
        or row["seed"] != sample.case.seed
        or row["draw"] != sample.case.index
        or (sample.physics and row["physics"] != sample.physics)
        or type(row["initial"]) is not bool
        or row["initial"] != (0 not in sample.case.dropped)
    ):
        raise ValueError("noncorresponding sample")


def rows(source, part, identities):
    repo, samples, base = C.store(*source.paths, part, source.pilot)
    identities[part] = repo.inventory()[1]
    other = base.read() if base is not None else repeat(None, len(samples))
    for i, ((row, x), sample, old) in enumerate(
        zip(repo.read(), samples, other, strict=True)
    ):
        match(row, sample, i)
        if old is not None:
            first, y = old
            expected = {k: v for k, v in first.items() if k != "full"}
            if row != expected or x.keys() & y.keys():
                raise ValueError("different coarse measurement")
            x = x | y
        if (x["refined"] & ~x["valid"]).any() or (
            not row["initial"] and (x["anchor"] == 0).any()
        ):
            raise ValueError("unobserved anchor")
        yield dict(row, part=part), x


def groups(metadata, split):
    if split not in ("train", "dev", "cal", "test"):
        raise ValueError("unknown grouping")
    physics = {}
    packed = {}
    for i, row in enumerate(metadata):
        key = row["physics"]
        name = row["group"]
        view = row["appearance"]
        stamp = (row["motion"], row["seed"], row["draw"], name)
        if physics.setdefault(key, stamp) != stamp:
            raise ValueError("physics changed across appearances")
        vs = packed.setdefault(name, {}).setdefault(key, {})
        if view in vs:
            raise ValueError("repeated observation")
        vs[view] = i
    held = split == "test"
    names = set(TEST) if held else set(MIXED) - {"outage"}
    if split == "train":
        names.remove("random")
    if set(packed) != names:
        raise ValueError("missing or unexpected motion set")
    result = {}
    for name, scene in packed.items():
        records = list(scene.values())
        if name in ("ordinary", "offset", "mixed"):
            if any(len(r) != 1 for r in records):
                raise ValueError("unmatched single presentation")
            result[name] = np.array([list(r.values()) for r in records])
            continue
        if split == "train":
            if name != "hard" or any(
                len(r) != 2 or "gap" not in r or len(set(r) & set(P.CORE)) != 1
                for r in records
            ):
                raise ValueError("incomplete training match")
            result[name] = np.array(
                [[next(i for k, i in r.items() if k != "gap")] for r in records]
            )
        else:
            expected = set(P.CORE) | ({"gap"} if name == "hard" or held else set())
            full = expected | set(P.EXTRA) if held else expected
            if any(set(r) not in (expected, full) for r in records):
                raise ValueError("incomplete view set")
            result[name] = np.array([[r[k] for k in P.CORE] for r in records])
        if held:
            for view in P.VIEWS:
                indices = np.array([[r[view]] for r in records if view in r])
                count = len(records) // 2 if view in P.EXTRA else len(records)
                if indices.shape != (count, 1):
                    raise ValueError("unmatched test subset")
                result[name + "_" + view] = indices
        elif name == "hard":
            result["outage"] = np.array([[r["gap"]] for r in records])
    return result


@dataclass(frozen=True)
class Data:
    identities: dict
    metadata: tuple
    sensor: dict
    groups: dict
    truth: np.ndarray
    reference: np.ndarray | None
    support: np.ndarray | None

    @property
    def motions(self):
        return {r["physics"] for r in self.metadata}


@dataclass(frozen=True)
class Source:
    paths: tuple[Path, ...]
    pilot: bool

    def open(self, split):
        names = {"train": M.TRAIN, "dev": M.DEV, "cal": M.CAL, "test": P.TEST}[split]
        ids = {}
        pool = []
        meta = []
        for part in names:
            for row, x in rows(self, part, ids):
                meta.append(row)
                pool.append(x)
        expected = set(SENSORS) | {"truth"}
        if split == "test":
            expected |= {"reference", "support"}
        if any(set(x) != expected for x in pool):
            raise ValueError("contaminated sensor columns")
        columns = {k: np.stack([v[k] for v in pool]) for k in sorted(expected)}
        truth = columns.pop("truth")
        reference = columns.pop("reference", None)
        support = columns.pop("support", None)
        return Data(
            ids, tuple(meta), columns, groups(meta, split), truth, reference, support
        )

    def manifest(self, *splits):
        # Opening every input catches corrupted measurement blocks even during scoring.
        seen = set()
        out = {}
        for s in splits:
            data = self.open(s)
            keys = data.motions
            if keys & seen:
                raise ValueError("drive reused between splits")
            seen.update(keys)
            out[s] = data.identities
            del data
        return out


def disjoint(*panels):
    seen = set()
    for data in panels:
        if not data.motions.isdisjoint(seen):
            raise ValueError("drive reused between splits")
        seen.update(data.motions)


def code(*modules):
    return previous.software(C, P, M, *modules) | {
        __name__: digest(Path(__file__).read_bytes())
    }
