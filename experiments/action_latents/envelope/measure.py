"""Calibrate geometric scores on starts. Reuse frozen probability thresholds."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from contact_study import screen
from .. import assessment as a
from .trial import STATUS

GEOMETRY = {
    "full": ("strip", "sweep", "poses"),
    "blind": ("strip", "sweep", "rigid", "command"),
}
SEED = 739199
DRAWS = 4000
PAIRS = {
    "full": [
        ("sweep", "strip"),
        ("sweep", "legacy"),
        ("sweep", "poses"),
        ("sweep_alarm", "sweep"),
        ("sweep_strict", "sweep"),
    ],
    "blind": [
        ("sweep_command", "strip_rigid"),
        ("sweep_command", "sweep_rigid"),
        ("sweep_command", "strip_command"),
        ("sweep_command", "legacy"),
    ],
}


@dataclass(frozen=True)
class Bundle:
    actual: np.ndarray
    hit: np.ndarray
    tape: dict

    def check(self):
        n = len(self.hit)
        if (
            n < 1
            or self.actual.shape != (n, 7, 4, 5)
            or not np.isfinite(self.actual).all()
            or self.hit.shape != (n, 7)
            or self.hit.dtype != bool
            or set(self.tape) != set(GEOMETRY)
        ):
            raise ValueError("unaligned starts")
        for sensor, keys in GEOMETRY.items():
            row = self.tape[sensor]
            a.Forecast(row["state"], row["risk"]).check(n)
            for key in keys:
                screen.checked(row[key], row["support"])
                if row[key].shape != self.hit.shape:
                    raise ValueError("unaligned observations")
        flag = self.tape["full"]["alarm"]
        score = self.tape["full"]["disagreement"]
        if (
            flag.dtype != np.uint8
            or flag.shape != (n,)
            or np.any(flag >= len(STATUS))
            or score.shape != (n,)
            or not np.isfinite(score).all()
        ):
            raise ValueError("invalid motion consistency results")
        return self

    def calibrate(self):
        self.check()
        return {
            sensor: {
                k: vars(
                    screen.calibrate(
                        self.tape[sensor][k], self.tape[sensor]["support"], self.hit, 1
                    )
                )
                for k in keys
            }
            for sensor, keys in GEOMETRY.items()
        }


def validate(table, count):
    if set(table) != set(GEOMETRY):
        raise ValueError("missing sensor budget")
    counts = set()
    for sensor, keys in GEOMETRY.items():
        if set(table[sensor]) != set(keys):
            raise ValueError("missing geometric variant")
        for fields in table[sensor].values():
            level = screen.Threshold(**fields)
            if level.percent != 1 or level.positive_groups > count:
                raise ValueError("incorrect strike budget")
            counts.add(level.positive_groups)
    if len(counts) != 1:
        raise ValueError("inconsistent calibration groups")
    return table


def masks(row, sensor, new, original):
    support = row["support"]

    def read(key, t):
        if t["percent"] != 1:
            raise ValueError("unexpected order statistic")
        return a.admit(row[key], support, t)

    channels = {k: read(k, new[k]) for k in GEOMETRY[sensor]}
    full = sensor == "full"
    risk = read("risk", original["risk" if full else "estimated_risk"])
    previous = read("strip", original["strip" if full else "estimated"])
    if full:
        screened = channels.copy()
        crossed = screened["sweep"]
        screened["sweep_alarm"] = crossed & (row["alarm"] < 2)[:, None]
        screened["sweep_strict"] = crossed & (row["alarm"] == 0)[:, None]
    else:
        screened = {
            f"{i}_{j}": channels[i] & channels[j]
            for i in ("strip", "sweep")
            for j in ("rigid", "command")
        }
        previous = previous & read("rigid", original["rigid"])
    screened["legacy"] = previous
    if any(np.any(v & ~support) for v in screened.values()):
        raise ValueError("new geometry cannot resurrect missing support")
    return {key: decision & risk for key, decision in screened.items()}, dict(
        support=support, risk=risk, **channels
    )


def describe(mask, hit):
    return dict(
        plans=int(mask.sum()),
        nonempty=int(mask.any(1).sum()),
        struck=int((mask & hit).sum()),
        positive_starts_admitted=int((mask & hit).any(1).sum()),
    )


def measure(data, table, fixed, *, draws=DRAWS):
    data.check()
    report = {}
    archive = {}
    for sensor, row in data.tape.items():
        groups, controls = masks(row, sensor, table[sensor], fixed)
        ranks = a.Forecast(row["state"], row["risk"]).ranks()["endpoint"]
        summaries = {}
        records = {}
        for name, mask in groups.items():
            total, record = a.choices(ranks, mask, data.actual, data.hit)
            summaries[name] = total
            records[name] = record
            archive[f"{sensor}.{name}.admitted"] = mask
            archive[f"{sensor}.{name}.selected"] = record["selected"]
        pairs = {}
        for new, old in PAIRS[sensor]:
            left, right = records[new], records[old]
            key = f"{new}-{old}"
            pairs[key] = dict(
                interval=a.paired(left, right, seed=SEED, draws=draws),
                altered=int((left["selected"][:, 0] != right["selected"][:, 0]).sum()),
                new_leak=int((left["leak"] & ~right["leak"]).sum()),
                removed_leak=int((right["leak"] & ~left["leak"]).sum()),
            )
        report[sensor] = dict(
            choices=summaries,
            screens={k: describe(v, data.hit) for k, v in controls.items()},
            paired=pairs,
        )
    report["alarm"] = {
        status: int((data.tape["full"]["alarm"] == i).sum())
        for i, status in enumerate(STATUS)
    }
    return report, archive
