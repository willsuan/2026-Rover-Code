"""Generated static air-temperature and step fixtures. No device inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..records import canonical, digest, natural
from . import ambient

FAULTS = (
    "none",
    "gap",
    "duplicate",
    "delay",
    "period",
    "saturation",
    "error",
    "missing",
    "range",
    "unstable",
    "drift",
    "nonlinear",
    "clock",
    "sensor",
)
SIGMA = 1.20


@dataclass(frozen=True)
class Device:
    slope: float
    offset: float
    shared: float

    def read(self, c, rng, bow=0.0):
        value = (
            self.slope * (c + bow * (1.0 - ((c - 20.0) / 30.0) ** 2))
            + self.offset
            + rng.normal(0, SIGMA)
        )
        return max(0, min(4095, round(value)))


def logger(seed):
    rng = np.random.default_rng([seed, 570309])
    return Device(rng.uniform(35, 47), rng.uniform(1150, 1350), rng.normal(0, 0.045))


def reference(seed, device, *, fault="none"):
    rng = np.random.default_rng([seed, 570317])
    doc = dict(
        format="ambient-linear-1",
        run=f"virtual-{seed}",
        epoch=11,
        source="bench-probe",
        boot="boot-1",
        id="air-1",
        reference="virtual-reference",
        point_u_c=0.025,
        common_u_c=0.045,
    )
    for role, levels, ms in (
        ("fit", [-10, 5, 20, 35, 50], 5000),
        ("before", [-2.5, 12.5, 42.5], 65000),
        ("after", [-2.5, 12.5, 42.5], 1300000),
    ):
        rows = []
        for j, t in enumerate(levels):
            actual = t - device.shared + rng.normal(0, doc["point_u_c"])
            if fault == "drift" and role == "after":
                actual += 0.75
            curve = 0.95 if fault == "nonlinear" else 0.0
            rows.append(
                dict(
                    id=f"{role}-{j}",
                    ms=ms + 10000 * j,
                    reference_c=t,
                    counts=[device.read(actual, rng, curve) for _ in range(9)],
                )
            )
        doc[role] = rows
    return canonical(doc) + b"\n"


def scope(seed, number):
    return dict(
        run=f"virtual-{seed}",
        site=f"station-{number}",
        subject=f"tile-{number}",
        epoch=11,
        capture=f"s{number}-ambient-r1",
        ms=310000 + 250000 * (number - 1),
    )


def exercise(seed, number, key=None, *, fault="none"):
    """Return two separate originals and the held temperature for scoring."""
    natural(seed, 0, 99999999)
    natural(number, 1, 4)
    if fault not in FAULTS:
        raise ValueError("ambient fault")
    if key is None:
        key = scope(seed, number)
    device = logger(seed)
    ref = reference(seed, device, fault=fault)
    rng = np.random.default_rng([seed, number, 570337])
    actual = float(rng.uniform(-7, 47))
    rows = []
    for i in range(ambient.SAMPLES):
        reading = actual
        if fault == "unstable" and i >= 17:
            reading += 1.0
        q = device.read(reading, rng)
        ms = key["ms"] + (i + 1 - ambient.SAMPLES) * ambient.PERIOD
        rows.append(
            dict(
                sequence=100 * number + i,
                ms=ms,
                received_ms=ms + int(rng.integers(7, 85)),
                count=q,
                status="ok",
            )
        )
    doc = dict(
        format="ambient-logger-1",
        source="bench-probe",
        boot="boot-1",
        calibration="air-1",
        reference_sha256=digest(ref),
        samples=rows,
        **{k: v for k, v in key.items() if k != "ms"},
    )
    sample = rows[10]
    if fault == "gap":
        del rows[10]
    elif fault == "duplicate":
        rows[10] = dict(rows[9])
    elif fault == "delay":
        sample["received_ms"] = sample["ms"] + 201
    elif fault == "period":
        sample["ms"] -= 60
    elif fault == "saturation":
        sample["count"] = 4095
    elif fault == "error":
        sample["status"] = "fault"
    elif fault == "missing":
        sample["count"] = None
    elif fault == "range":
        sample["count"] = 14
    elif fault == "clock":
        doc["epoch"] += 1
    elif fault == "sensor":
        doc["source"] = "replacement"
    return ref, canonical(doc) + b"\n", actual


def packet(seed, number, *, fault="none"):
    def make(key):
        ref, raw, _ = exercise(seed, number, key, fault=fault)
        return ambient.package(ref, raw)

    return make
