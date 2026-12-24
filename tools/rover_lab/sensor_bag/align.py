"""Fit observed gyro readings to a previously recorded 50 Hz drive trace."""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import numpy as np

import rate_review as drive
import visual_review as visual
from rover_replay import rate_stream as rates
from rover_replay.records import digest
from visual_motion.imu import level

from .pairs import around, choose, pair
from .profile import MS, require
from .scan import quantiles


@dataclass(frozen=True)
class Selection:
    audit: dict
    slots: list
    body: dict | None
    errors: list

    @property
    def indices(self):
        return [i for i in self.slots if i is not None]


def ceil_ms(ns):
    return (ns + MS - 1) // MS


def observe(run, times, row):
    """Charge sub-tick mismatch to the gyro clock. Preserve raw times in the audit."""
    p = run.p
    expected = row.taken.ms * MS
    gate = (2 - row.taken.error_ms) * MS - p.imu.bound_ns
    if gate < 0:
        return None, None, "clock_budget"
    candidates = around(times, expected, gate)
    if not candidates:
        return None, None, "missing"
    if len(candidates) != 1:
        return None, None, "ambiguous"
    index = candidates[0]
    data = run.events["imu"][index]
    uncertainty = ceil_ms(abs(data.time - expected) + p.imu.bound_ns)
    # Never use rounding to excuse an early receipt or a late task.
    if data.ready < expected + uncertainty * MS:
        return index, None, "early"
    ready = ceil_ms(data.ready)
    if ready >= row.taken.ms + rates.TICK_MS - uncertainty:
        return index, None, "late"
    omega = p.rotation @ run.values[index][0]
    item = dict(
        index=row.index,
        taken=dict(ms=row.taken.ms, epoch=p.epoch, error_ms=uncertainty),
        received_ms=ready,
        healthy=True,
        known_stationary=row.known_stationary,
        rad_s=omega.tolist(),
    )
    return index, item, "selected"


def gravity(run, indices):
    # 'specific_force' is required. Filtered acceleration with gravity removed
    # cannot provide a stationary reference direction.
    rest = np.stack(
        [run.p.rotation @ run.values[i][1] for i in indices[: rates.ZERO + 1]]
    )
    mean = rest.mean(0)
    norm = float(np.linalg.norm(mean))
    spread = float(np.max(np.linalg.norm(rest - mean, axis=1)))
    require(
        8.8 <= norm <= 10.8 and spread <= 1.0, "inconsistent stationary specific force"
    )
    up = mean / norm
    level(up)
    return up.tolist(), dict(norm_mps2=norm, peak_residual_mps2=spread)


def select(run, raw_rates=None):
    p = run.p
    pairs, stats = pair(run)
    errors = []
    if not pairs:
        errors.append("no eligible stereo exposure")
    audit = dict(format="sensor-alignment-1", **run.summary(), pairing=stats)
    if raw_rates is None:
        return Selection(audit, list(range(len(pairs))), None, errors)
    require(p.imu is not None, "motion extraction requires the IMU profile")
    origin, launch, rows = drive.decode(raw_rates)
    require(
        (origin, launch.run, launch.epoch) == (p.origin, p.run, p.epoch),
        "unmatched run, origin or clock epoch",
    )
    require(
        launch.layout in visual.E.MODES, "unsupported wheel layout for camera motion"
    )
    drive.review(raw_rates)
    times = [x.time for x in run.events["imu"]]
    indices = []
    gyro = []
    details = []
    for row in rows:
        i, sample, status = observe(run, times, row)
        indices.append(i)
        gyro.append(sample)
        e = run.events["imu"][i] if i is not None else None
        details.append(
            dict(
                index=row.index,
                source=i,
                status=status,
                capture_ns=e.time if e else None,
                receipt_ns=e.ready if e else None,
                delta_ns=e.time - row.taken.ms * MS if e else None,
            )
        )
    joined = [i for i, v in zip(indices, gyro, strict=True) if v is not None]
    require(joined == sorted(set(joined)), "reused gyro")
    audit.update(
        rates_sha256=digest(raw_rates),
        imu=dict(
            association=details,
            counts=dict(Counter(u["status"] for u in details)),
            unused=len(times) - len(joined),
            delta_ns=quantiles(
                [u["delta_ns"] for u in details if u["status"] == "selected"]
            ),
        ),
    )
    slots = []
    ledger = []
    lt = [x.left_ns for x in pairs]
    for tick in range(rates.ZERO, len(rows), rates.BLOCK):
        row = rows[tick]
        idx, reason = choose(pairs, lt, p, row, gyro[tick])
        slots.append(idx)
        ledger.append(
            dict(tick=tick, expected_ms=row.taken.ms, pair=idx, status=reason)
        )
    valid = [i for i in slots if i is not None]
    require(valid == sorted(set(valid)), "reused exposure")
    audit["motion"] = dict(
        slots=ledger,
        counts=dict(Counter(x["status"] for x in ledger)),
        unused_pairs=len(pairs) - len(valid),
        optical_intervals=sum(
            a is not None and b is not None for a, b in zip(slots, slots[1:])
        ),
    )
    if not valid:
        errors.append("no stereo exposure on the drive grid")
    if len(joined) != len(rows):
        errors.append("missing, ambiguous or invalid gyro opportunity")
        return Selection(audit, slots, None, errors)
    body = dict(
        format=visual.FORMAT,
        run=p.run,
        epoch=p.epoch,
        origin=origin,
        source=p.imu_source,
        calibration=p.imu_calibration,
        axes="forward-left-up",
        units="ms-radps-m",
        body_from_optical=p.mount.tolist(),
        usable_rows=p.rows,
        rates_sha256=digest(raw_rates),
        gyro=gyro,
    )
    try:
        body["up_at_rest"], audit["rest"] = gravity(run, indices)
        _, bias = visual.validate_imu(body, launch, rows)
        audit["bias_rad_s"] = bias.tolist()
    except ValueError as exc:
        errors.append(str(exc))
    return Selection(audit, slots, body, errors)
