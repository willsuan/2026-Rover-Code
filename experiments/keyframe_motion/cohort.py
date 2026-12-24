"""Immutable captures and grouping rules shared by training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from rover_replay.records import canonical, digest, seal
from . import cases as C, capture, edges, design, model

MIX = {"hard": 0.5, "random": 0.25, "mixed": 0.25}


def software(*extra):
    modules = [capture, C, edges, design, model, *extra]
    return {m.__name__: digest(Path(m.__file__).read_bytes()) for m in modules} | {
        __name__: digest(Path(__file__).read_bytes())
    }


def save(path, raw, verify):
    if verify:
        if path.read_bytes() != raw:
            raise ValueError("changed keyframe result " + path.name)
    else:
        seal(path, raw)
    return digest(raw)


def store(path, doc, verify):
    return save(path, canonical(doc) + b"\n", verify)


@dataclass(frozen=True)
class Data:
    ids: dict
    metadata: tuple
    sensor: dict
    truth: np.ndarray
    reference: np.ndarray | None
    support: np.ndarray | None

    @property
    def motions(self):
        return {r["physics"] for r in self.metadata}


@dataclass(frozen=True)
class Source:
    search: Path
    pool: Path
    root: Path
    pilot: bool = False

    def read(self, *names):
        if not names or len(set(names)) != len(names):
            raise ValueError("duplicate or empty capture request")
        ids = {}
        metadata = []
        samples = []
        for name in names:
            repo, items = capture.store(
                self.search, self.pool, self.root, name, self.pilot
            )
            ids[name] = repo.inventory()[1]
            for i, (row, x) in enumerate(repo.read()):
                item = items[i]
                if (
                    row["index"] != i
                    or row["group"] != item.group
                    or row["appearance"] != item.appearance
                    or row["seed"] != item.case.seed
                    or row["draw"] != item.case.index
                    or (item.physics and row["physics"] != item.physics)
                    or type(row["initial"]) is not bool
                    or (not row["initial"] and (x["anchor"] == 0).any())
                    or set(x) != set(samples[0] if samples else x)
                ):
                    raise ValueError("misidentified capture")
                metadata.append(dict(row, part=name))
                samples.append(x)
        x = {k: np.stack([v[k] for v in samples]) for k in samples[0]}
        truth = x.pop("truth")
        reference = x.pop("reference", None)
        support = x.pop("support", None)
        return Data(ids, tuple(metadata), x, truth, reference, support)

    def development(self, training=True):
        dev = self.read("dev")
        groups = grouped(dev)
        if not training:
            return dev, groups
        fit = self.read(*C.TRAIN)
        if len(fit.motions) != len(fit.metadata) or fit.motions & dev.motions:
            raise ValueError("reused training examples")
        return fit, dev, groups


def grouped(data):
    groups = {k: {} for k in MIX}
    seen = {}
    for i, r in enumerate(data.metadata):
        identity = r["physics"]
        if seen.setdefault(identity, (r["motion"], r["group"])) != (
            r["motion"],
            r["group"],
        ):
            raise ValueError("inconsistent motion across appearances")
        views = groups[r["group"]].setdefault(identity, {})
        if r["appearance"] in views:
            raise ValueError("duplicate appearance")
        views[r["appearance"]] = i
    keys = {}
    for name, motions in groups.items():
        if not motions or any(
            (len(v) != 1 if name == "mixed" else set(v) != set(C.CORE))
            for v in motions.values()
        ):
            raise ValueError("missing appearance")
        keys[name] = np.array([list(v.values()) for v in motions.values()])
    return keys


def score(truth, poses, groups):
    d = np.linalg.norm(poses[..., :2] - truth[..., :2], axis=-1)
    if not np.isfinite(d).all() or d.ndim != 2:
        raise ValueError("bad development output")
    scores = {}
    total = 0.0
    for name, amount in MIX.items():
        values = d[groups[name]].mean(1)
        end = values[:, -1]
        p95 = float(np.quantile(end, 0.95))
        mean = float(end.mean())
        path = float(values.mean())
        cost = mean + 0.25 * p95 + 0.5 * path
        scores[name] = dict(
            motions=len(end), mean_m=mean, path_m=path, p95_m=p95, cost_m=cost
        )
        total += amount * cost
    return dict(cost_m=total, groups=scores)
