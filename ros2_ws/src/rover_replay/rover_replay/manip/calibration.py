"""Robust arm calibration from joint feedback and independently surveyed tip positions."""

from __future__ import annotations

import csv
import io
from dataclasses import asdict, dataclass

import numpy as np

from ..records import digest, finite, natural
from .arm import Model, NAMES

FIELDS = ("id", "split", *(f"{x}_rad" for x in NAMES), "x_m", "y_m", "z_m", "sigma_m")


def _model(x):
    return Model(
        5,
        *map(float, x[:4]),
        zero=tuple(map(float, x[4:])),
        calibration="survey-fit-v1",
    )


def evaluate(q, x):
    """Position and derivatives for eight parameters. Roll cannot move this axial tip."""
    a, b, t, h = x[:4]
    yaw = q[:, 0] + x[4]
    shoulder = q[:, 1] + x[5]
    forearm = shoulder + q[:, 2] + x[6]
    pitch = forearm + q[:, 3] + x[7]
    angles = np.stack((shoulder, forearm, pitch), axis=1)
    c, s = np.cos(angles), np.sin(angles)
    lengths = np.array([a, b, t])
    radial = c * lengths
    vertical = s * lengths
    cy, sy = np.cos(yaw), np.sin(yaw)
    r = radial.sum(1)
    xyz = np.column_stack([r * cy, r * sy, h + vertical.sum(1)])
    j = np.zeros((len(q), 3, 8))
    j[:, 0, :3] = c * cy[:, None]
    j[:, 1, :3] = c * sy[:, None]
    j[:, 2, :3] = s
    j[:, 2, 3] = 1.0
    j[:, 0, 4] = -sy * r
    j[:, 1, 4] = cy * r
    for k in range(3):
        dr = -vertical[:, k:].sum(1)
        j[:, 0, 5 + k] = cy * dr
        j[:, 1, 5 + k] = sy * dr
        j[:, 2, 5 + k] = radial[:, k:].sum(1)
    return xyz, j


@dataclass(frozen=True, slots=True)
class Calibration:
    arm: Model
    sigma: tuple[float, ...]
    fit_rows: int
    validation_rows: int
    flagged: tuple[str, ...]
    condition: float
    initial_p95_m: float
    heldout_p95_m: float
    source_sha256: str


def calibrate(raw: bytes, nominal: Model = Model()) -> Calibration:
    if nominal.axes != 5:
        raise ValueError("five-axis survey required")
    reader = csv.reader(io.StringIO(raw.decode("utf8")), strict=True)
    if tuple(next(reader, ())) != FIELDS:
        raise ValueError("unexpected survey header")
    samples = {"fit": [], "check": []}
    seen = set()
    for row in reader:
        if (
            len(row) != len(FIELDS)
            or not row[0]
            or row[0] in seen
            or row[1] not in samples
        ):
            raise ValueError("duplicate or malformed survey")
        seen.add(row[0])
        nums = tuple(float(v) for v in row[2:])
        if (
            not finite(*nums)
            or not nominal.within(nums[:5])
            or not 0.00005 <= nums[-1] <= 0.02
        ):
            raise ValueError("invalid survey quantities")
        samples[row[1]].append((row[0], nums))
    if len(samples["fit"]) < 18 or len(samples["check"]) < 8:
        raise ValueError("insufficient fit or holdout poses")
    ids, records = zip(*samples["fit"])
    train = np.asarray(records)
    test = np.asarray([row for _, row in samples["check"]])
    if set(map(tuple, train[:, :4])) & set(map(tuple, test[:, :4])):
        raise ValueError("fit pose reused as validation")
    base = np.array(
        [nominal.upper, nominal.lower, nominal.tool, nominal.height, *nominal.zero]
    )
    current = base.copy()
    for _ in range(22):
        pos, j = evaluate(train, current)
        error = train[:, 5:8] - pos
        norm = np.linalg.norm(error, axis=1) / train[:, -1]
        scale = np.sqrt(np.minimum(1.0, 2.8 / np.maximum(norm, 1e-12))) / train[:, -1]
        design = (j * scale[:, None, None]).reshape(-1, 8)
        rhs = (error * scale[:, None]).reshape(-1)
        condition = float(np.linalg.cond(design))
        if not np.isfinite(condition) or condition > 500:
            raise ValueError("unobservable_calibration")
        delta = np.linalg.lstsq(design, rhs, rcond=None)[0]
        current += delta
        if np.linalg.norm(delta) < 1e-10:
            break
    else:
        raise ValueError("calibration_did_not_converge")
    m = _model(current)
    if np.max(np.abs(current[:4] - base[:4])) > 0.04:
        raise ValueError("outside_calibration_fixture")
    posterior = np.linalg.inv(np.einsum("ij,ik->jk", design, design))
    std = np.sqrt(np.diag(posterior) * max(1.0, float(rhs @ rhs) / (len(rhs) - 8)))
    flagged = tuple(k for k, v in zip(ids, norm) if v > 4.5)
    if len(flagged) > len(train) // 5:
        raise ValueError("inconsistent_survey")

    def score(x):
        residuals = np.linalg.norm(evaluate(test, x)[0] - test[:, 5:8], axis=1)
        return float(np.percentile(residuals, 95))

    return Calibration(
        m,
        tuple(map(float, std)),
        len(train),
        len(test),
        flagged,
        condition,
        score(base),
        score(current),
        digest(raw),
    )


def hidden_model():
    return Model(
        5,
        0.3634,
        0.3173,
        0.1062,
        0.4020,
        (0.006, -0.009, 0.011, -0.0065),
        "hidden-fixture",
    )


def fixture(seed=433):
    rng = np.random.default_rng(natural(seed))
    actual = hidden_model()
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(FIELDS)
    for i in range(140):
        q = tuple(
            map(
                float,
                rng.uniform([-1.2, 0.1, -2.0, -1.0, -2.1], [1.3, 1.4, -0.4, 1.0, 2.1]),
            )
        )
        pt = np.asarray(actual.forward(q).tip) + rng.normal(0.0, 0.00023, 3)
        if i < 100 and i % 23 == 3:
            pt[1] += 0.014
        out.writerow([f"p{i:03}", "fit" if i < 100 else "check", *q, *pt, 0.00023])
    return buf.getvalue().encode()


def describe(raw):
    return asdict(calibrate(raw))
