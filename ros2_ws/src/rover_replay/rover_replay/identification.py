"""Estimate effective kinematics and actuator response from synchronized CSV."""

from __future__ import annotations

import csv
import io
import math
from dataclasses import asdict, dataclass

import numpy as np

from .drive import Geometry, Plant, Response, WHEELS
from .geometry import Pose
from .records import digest, natural

COLUMNS = (
    "ms",
    "left_request_mps",
    "right_request_mps",
    *(name + "_radps" for name in WHEELS),
    "external_mps",
    "external_radps",
)


def load_trace(raw: bytes) -> np.ndarray:
    rows = csv.reader(io.StringIO(raw.decode("utf-8")), strict=True)
    if tuple(next(rows, ())) != COLUMNS:
        raise ValueError("trace header or units")
    values = np.array([[float(x) for x in row] for row in rows], dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[1] != len(COLUMNS)
        or len(values) < 160
        or not np.isfinite(values).all()
    ):
        raise ValueError("need at least 160 complete aligned rows")
    gaps = np.diff(values[:, 0])
    if (
        values[0, 0] < 0
        or not np.equal(values[:, 0], np.floor(values[:, 0])).all()
        or not 1 <= gaps[0] <= 100
        or not (gaps == gaps[0]).all()
    ):
        raise ValueError("expected uniform integer timestamps, no gaps")
    if np.max(np.abs(values[:, 1:3])) > 1.200001 or np.max(np.abs(values[:, 3:9])) > 20:
        raise ValueError("outside fixture range")
    return values


def _robust(a, b):
    """Huber IRLS, returning coefficients and a robust residual scale."""
    if np.linalg.cond(a) > 100:
        raise ValueError("poor excitation or dependent predictors")
    w = np.ones(len(b))
    for _ in range(12):
        root = np.sqrt(w)
        coef = np.linalg.lstsq(a * root[:, None], b * root, rcond=None)[0]
        residual = b - a @ coef
        sigma = max(1e-7, 1.4826 * np.median(np.abs(residual - np.median(residual))))
        w = np.minimum(1.0, 1.345 * sigma / np.maximum(1e-12, np.abs(residual)))
    return coef, float(sigma)


def _response(u, y, dt):
    candidates = []
    for delay in range(11):
        lag = 11
        design = np.column_stack((y[lag - 1 : -1], u[lag - delay : len(u) - delay]))
        try:
            (a, b), _ = _robust(design, y[lag:])
            if 0 < a < 1:
                model = Response(delay, -dt / math.log(float(a)), float(b / (1 - a)))
                err = float(np.median(np.abs(y[lag:] - design @ np.array([a, b]))))
                candidates.append((err, delay, model))
        except ValueError:
            continue
    if not candidates:
        raise ValueError("unsupported lag, direction or gain")
    return min(candidates)[2]


@dataclass(frozen=True, slots=True)
class Fit:
    geometry: Geometry
    left: Response
    right: Response
    train_rows: int
    holdout_rows: int
    speed_p95_mps: float
    turn_p95_radps: float
    nominal_speed_p95_mps: float
    nominal_turn_p95_radps: float
    response_p95_mps: float
    source_sha256: str


def _p95(x):
    return float(np.percentile(np.abs(x), 95))


def identify(raw: bytes) -> Fit:
    """Rows give requests for tick k and observations at its end.

    Hold out a contiguous final third. Effective radius includes mean slip.
    This cannot separate wheel compression, encoder scaling and traction.
    """
    x = load_trace(raw)
    n = 2 * len(x) // 3
    dt = float(x[1, 0] - x[0, 0]) / 1000
    wheels = np.column_stack(
        (np.median(x[:, 3:6], axis=1), np.median(x[:, 6:9], axis=1))
    )
    if np.any(
        np.quantile(np.abs(x[:n, 3:9] - np.repeat(wheels[:n], 3, axis=1)), 0.9, axis=0)
        > 0.8
    ):
        raise ValueError("persistent wheel disagreement")
    if np.any(x[:n, 1:3].min(axis=0) > -0.1) or np.any(x[:n, 1:3].max(axis=0) < 0.1):
        raise ValueError("bidirectional training trace required")
    radii, _ = _robust(wheels[:n] / 2, x[:n, 9])
    difference = wheels[:, 1] * radii[1] - wheels[:, 0] * radii[0]
    if np.std(difference[:n]) < 0.1:
        raise ValueError("insufficient turning")
    inv_track, _ = _robust(difference[:n, None], x[:n, 10])
    if inv_track[0] <= 0:
        raise ValueError("inverted yaw or missing turn evidence")
    g = Geometry(float(radii[0]), float(radii[1]), 1 / float(inv_track[0]))
    responses = [_response(x[:n, 1 + k], wheels[:n, k] * 0.14, dt) for k in range(2)]
    obs = wheels[n:]
    valid = x[n:]
    model = Plant(Pose(0, 0, 0), g, *responses, int(round(dt * 1000)))
    predictions = []
    for left, right in x[:, 1:3]:
        model.step(float(left), float(right), enabled=True)
        predictions.append([model.rates[0] * 0.14, model.rates[3] * 0.14])
    return Fit(
        g,
        *responses,
        n,
        len(x) - n,
        _p95(valid[:, 9] - obs @ radii / 2),
        _p95(valid[:, 10] - difference[n:] / g.track_m),
        _p95(valid[:, 9] - obs.mean(axis=1) * 0.14),
        _p95(valid[:, 10] - (obs[:, 1] - obs[:, 0]) * 0.14 / 0.93),
        _p95(np.asarray(predictions[n:]) - obs * 0.14),
        digest(raw),
    )


def fixture(seed=781, rows=1350) -> bytes:
    natural(seed)
    natural(rows, 160, 100000)
    rng = np.random.default_rng(seed)
    model = Plant(
        Pose(0, 0, 0),
        Geometry(0.13, 0.143, 1.067),
        Response(2, 0.12, 0.95),
        Response(3, 0.16, 1.04),
    )
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(COLUMNS)
    for i in range(rows):
        if i % 25 == 0:
            req = tuple(float(v) for v in rng.uniform(-0.85, 0.85, 2))
        model.step(*req, enabled=True)
        enc = np.array(model.rates) + rng.normal(0, 0.009, 6)
        speed = model.v + rng.normal(0, 0.003)
        turn = model.w + rng.normal(0, 0.005)
        if i % 53 == 0:
            speed += 0.25
            enc[1] += 1.4
            turn -= 0.5
        out.writerow([i * 20, *req, *enc, speed, turn])
    return buf.getvalue().encode()


def describe(raw):
    return asdict(identify(raw))
