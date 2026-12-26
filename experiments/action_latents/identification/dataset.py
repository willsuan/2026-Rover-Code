"""Bind a physical forecast and a stationary or moving history to its memory."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .. import corpus, portable, assessment
from ..missing_rates import replay
from . import memory, record


@dataclass(frozen=True)
class Dataset:
    fields: np.ndarray
    base: np.ndarray
    actual: np.ndarray
    hit: np.ndarray
    moving: np.ndarray
    guards: dict
    source: str
    calibration: str
    part: str
    fault: str

    def __len__(self):
        return len(self.moving)

    def forecast(self, states=None):
        return assessment.Forecast(
            self.base if states is None else states, self.guards["risk"]
        ).check(len(self))

    def check(self):
        n = len(self)
        self.forecast()
        assessment.check_physical(self.forecast(), self.actual)
        if (
            self.fields.shape != (n, 5, 7, 4, memory.CHANNELS)
            or not np.isfinite(self.fields).all()
            or self.moving.shape != (n,)
            or self.moving.dtype != bool
            or self.hit.shape != (n, 7)
            or self.hit.dtype != bool
            or self.fields[:, 0, :, :, memory.COMMON :].any()
            or np.any(
                self.fields[:, :, :, :, : memory.COMMON]
                != self.fields[:, :1, :, :, : memory.COMMON]
            )
        ):
            raise ValueError("unaligned test features")
        if (
            any(
                x.shape != (n, 7) or not np.isfinite(x).all()
                for x in self.guards.values()
            )
            or self.guards["support"].dtype != bool
        ):
            raise ValueError("invalid original guard")
        return self


def assignments(count, part, fault):
    if fault == "same":
        return np.arange(count)
    if part == "test" and fault == "substitute" and count % corpus.SHARD == 0:
        return np.roll(np.arange(count).reshape(-1, corpus.SHARD), 1, axis=1).ravel()
    if part == "lag_grip" and fault == "old":
        return np.arange(count)
    raise ValueError("unknown calibration intervention")


def features(system, instrument, sample, gyro):
    result = system.inspect("mixture", sample, portable.STAMP)
    estimates = instrument.all_cases(gyro)
    base = result.review.forecast.state[0]
    encoded = memory.encode(
        instrument.family, estimates, sample["past"], sample["plans"], base
    )
    return dict(
        fields=encoded,
        base=base,
        moving=bool(sample["past"].any()),
        risk=result.review.forecast.probability[0],
        strip=result.review.strip,
        support=result.eligible,
        rigid=result.rigid.strip,
    )


def match_old(source, group, entry, nominal):
    """The commands match across the two cohorts. Their files must not be interchanged."""
    if any(entry[key] != nominal[key] for key in ("first", "count")):
        raise ValueError("unpaired nominal block")
    raw = corpus.read(source, "test", nominal, keys=("past", "plans"))
    for key in ("past", "plans"):
        if not np.array_equal(raw[key], group[key]):
            raise ValueError("unmatched old response")


def join(root, pads, system, part, signature, *, pilot=False, fault="same"):
    if pilot and part not in ("fit", "dev"):
        raise ValueError("development only")
    source = root / "source"
    cfg, items, identity = corpus.catalog(source, part)
    other = "test" if fault == "old" else part
    linked = identity
    nominal = {}
    if other != part:
        original, records, linked = corpus.catalog(source, other)
        if original != corpus.recipe("test", corpus.COUNTS["test"]):
            raise ValueError("incomplete nominal cohort")
        nominal = {e["first"]: e for e in records}
    pad = record.load(pads, other, linked, signature, pilot=pilot)
    n = len(pad.observation) if pilot else corpus.COUNTS[part]
    if (
        not pilot
        and cfg != corpus.recipe(part, n)
        or n > cfg["groups"]
        or not pilot
        and part in ("fit", "dev")
        and system.response.training["source"][part] != identity
    ):
        raise ValueError("incompatible sources")
    mapping = assignments(n, part, fault)
    instrument = memory.Instrument.load(system.response.family)
    needed = [e for e in items if e["first"] < n]
    records = []
    for e in needed:
        group = corpus.read(
            source, part, e, keys=tuple(sorted(replay.IMAGES | {"gyro"}))
        )
        if other != part:
            match_old(source, group, e, nominal[e["first"]])
        for j in range(min(n - e["first"], e["count"])):
            active = {k: x[j] for k, x in group.items()}
            row = mapping[e["first"] + j]
            records.append(features(system, instrument, active, pad.observation[row]))
    values = {k: np.stack([x[k] for x in records]) for k in records[0]}
    # Targets are decompressed separately after the causal arrays are complete.
    names = ("path", "slip", "tilt", "first_ms")
    groups = [corpus.read(source, part, e, keys=names) for e in needed]
    labels = {k: np.concatenate([g[k] for g in groups])[:n] for k in names}
    truth = np.concatenate(
        [
            labels["path"][:, :, 4::5],
            labels["slip"][:, :, 4::5, None],
            labels["tilt"].reshape(n, 7, 4, 5).max(3, keepdims=True),
        ],
        axis=3,
    )
    out = Dataset(
        values.pop("fields"),
        values.pop("base"),
        truth,
        labels["first_ms"] < 65535,
        values.pop("moving"),
        values,
        identity,
        signature,
        part,
        fault,
    )
    return out.check()
