"""Rebuild forecasts from locked models. Keep the endpoint stream separate."""

from __future__ import annotations
from dataclasses import dataclass
import io
from pathlib import Path
import numpy as np

from rover_replay.records import parse
from .. import recordings as rec, assessment, study, audit, predict
from . import radius


@dataclass(frozen=True)
class Tape:
    start: np.ndarray
    end: np.ndarray
    route: np.ndarray
    change: np.ndarray
    x: np.ndarray
    fixed: float
    scaled: np.ndarray
    error: np.ndarray

    def __post_init__(self):
        n = len(self.start)
        for clock in [self.start, self.end]:
            rec.require_time(clock, (n,))
        if (abs((self.end - self.start) - 2 * rec.NS) > 50_000_000).any():
            raise ValueError("not a two-second forecast")
        radius.vector(self.error, n)
        radius.vector(self.scaled, n)
        radius.check(self.x)
        if (
            self.x.shape[0] != n
            or not np.isfinite(self.fixed)
            or self.fixed <= 0
            or self.route.shape != (n,)
            or self.route.dtype != np.int64
            or self.change.shape != (n,)
            or self.change.dtype != bool
            or (self.scaled <= 0).any()
            or (self.route < 0).any()
            or (np.diff(self.route) < 0).any()
        ):
            raise ValueError("unordered or incomplete forecast stream")
        consecutive = np.diff(self.route) == 0
        for clock in [self.start, self.end]:
            if (np.diff(clock)[consecutive] <= 0).any():
                raise ValueError("clock reversal")


def times(data, panel):
    start = np.empty_like(panel.row)
    end = np.empty_like(panel.row)
    for i, (name, (_, sha)) in enumerate(rec.catalog(panel.split).items()):
        ix = panel.route == i
        if not ix.any():
            continue
        times, *_ = audit.table(audit.verified(data / (name + ".csv"), sha))
        stamp = np.asarray(times, dtype=np.int64)
        start[ix] = stamp[panel.row[ix]]
        end[ix] = stamp[panel.row[ix] + rec.STEPS]
    return start, end


@dataclass(frozen=True)
class Source:
    data: Path
    folder: Path
    roster: predict.Roster
    choice: dict

    @classmethod
    def open(cls, data, folder, models, selection):
        roster = predict.Roster.load(models)
        choice = study.validate(
            (folder / "selection.json").read_bytes(), selection, roster
        )
        if choice["chosen"] != ["saturated", "teacher"]:
            raise ValueError("this monitor compares the original pair only")
        return cls(data, folder, roster, choice)

    def pack(self, part, trial="observed", comparison=None):
        if part == "dev" and trial == "observed" and comparison is None:
            name = "development"
            expected = self.choice["reference"]
        elif part in rec.RESERVED and trial in ("observed", "frozen") and comparison:
            name = part + "-" + trial
            expected = comparison["summaries"][name]
        else:
            raise ValueError("unsupported sequence or feedback")
        entry = parse(audit.verified(self.folder / (name + ".json"), expected))
        if (
            entry["site"] != part
            or entry["trial"] != trial
            or entry["chosen"] != self.choice["chosen"]
            or entry["bands"] != self.choice["bands"]
        ):
            raise ValueError("monitor streams do not match the selected study")
        panel = rec.load(self.data, part)
        packet = panel.request
        if trial == "frozen":
            packet = packet.intervene(trial)
        base = self.roster.physical(packet)["saturated"]
        teacher, sigma, _ = self.roster.learned(packet, "teacher", False)
        departure = np.linalg.norm(teacher[:, -1, :2] - base[:, -1, :2], axis=1)
        x = radius.features(packet, sigma, departure)
        band = self.choice["bands"]["teacher"]
        scaled = assessment.scale(sigma) * band["multiplier"]
        # Measured labels enter only the retrospective stream.
        errors = assessment.errors(teacher, panel.trajectory)
        raw = audit.verified(self.folder / (name + ".npz"), entry["rows"])
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            for key, v in {
                "route": panel.route,
                "index": panel.row,
                "spread_teacher": sigma,
                "error_teacher": errors,
                "error_saturated": assessment.errors(base, panel.trajectory),
            }.items():
                if not np.array_equal(v, z[key]):
                    raise ValueError("changed forecast, measurement or row order")
        return Tape(
            *times(self.data, panel),
            panel.route,
            panel.masks()["transition"],
            x,
            band["fixed_m"],
            scaled,
            errors[:, 0],
        )
