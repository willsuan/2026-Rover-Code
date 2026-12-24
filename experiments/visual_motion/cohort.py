"""Bind raw pixel summaries to fixed split identities. Keep labels out of View."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rover_replay.records import digest
from wheel_localization import signals as S, model as W, features
from . import archive as A, scene as C, evidence as E, fusion as F, optical


@dataclass(frozen=True)
class Panel:
    rows: list
    measurements: dict
    truth: np.ndarray
    identities: dict

    def view(self, mode):
        q = self.measurements
        return E.View(S.Evidence.select(q["raw"], mode), q["images"], q["quality"])

    def as_archive(self):
        return self.rows, dict(self.measurements, truth=self.truth)


def load(root, parts, *, pilot=False):
    if not parts or len(set(parts)) != len(parts):
        raise ValueError("repeated partition")
    if E.OPTICAL != optical.SOLVERS:
        raise ValueError("camera solver order")
    ids = {}
    rows = []
    raw = {}
    for name in parts:
        repo = A.repository(root, name, pilot=pilot)
        records, x = A.read(repo)
        rows.extend(records)
        ids[name] = repo.inventory()[1]
        for k, v in x.items():
            raw.setdefault(k, []).append(v)
    arrays = {k: np.concatenate(v) for k, v in raw.items()}
    labels = arrays.pop("truth")
    return Panel(rows, arrays, labels, ids)


def independent(groups):
    """Each cohort contributes the base drives exactly once."""
    seen = set()
    for panel in groups:
        for row in panel.rows:
            key = row["physics"]
            if key in seen:
                raise ValueError("reused trajectory")
            seen.add(key)


def sources(root, *, pilot=False):
    return {
        k: A.repository(root, k, pilot=pilot).inventory()[1] for k in (*C.TRAIN, "dev")
    }


def training(root, *, pilot=False):
    a = load(root, C.TRAIN, pilot=pilot)
    b = load(root, ("dev",), pilot=pilot)
    independent([a, b])
    return a, b, {**a.identities, **b.identities}


def code():
    ids = {
        m.__name__: digest(Path(m.__file__).read_bytes())
        for m in (A, S, W, features, E, F)
    }
    ids["cohort"] = digest(Path(__file__).read_bytes())
    return ids
