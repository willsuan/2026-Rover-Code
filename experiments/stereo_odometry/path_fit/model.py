"""Memoryless stereo-increment corrections with explicit magnitude limits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# One coefficient per scale feature. Three coefficients per angular feature.
WIDTH = {
    "factory": (0, 0),
    "scalar": (0, 0),
    "drift": (0, 1),
    "twist": (0, 6),
    "response": (6, 0),
    "joint": (6, 9),
}
FAMILIES = ("drift", "twist", "response", "joint")
ANGULAR = ("drift", "twist", "joint")
MAX_SCALE_CHANGE = 0.01


def width(name):
    k, m = WIDTH[name]
    return k + 3 * m


def skew(v):
    """Batch of matrices S with S(v) @ x = cross(v, x)."""
    x, y, z = v.T
    zero = np.zeros_like(x)
    return np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=1).reshape(-1, 3, 3)


def rotations(v):
    """Exponential and its left Jacobian for the small bounded updates."""
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("rotation vectors")
    q = (v * v).sum(axis=1)[:, None, None]
    if np.any(q > 0.01**2):
        raise ValueError("small-angle domain")
    a = 1 - q / 6 + q * q / 120 - q * q * q / 5040
    b = 0.5 - q / 24 + q * q / 720 - q * q * q / 40320
    c = 1 / 6 - q / 120 + q * q / 5040 - q * q * q / 362880
    s = skew(v)
    ss = s @ s
    eye = np.eye(3)
    return eye + a * s + b * ss, eye + b * s + c * ss


def log_rotation(r):
    # Accepted input rotations are smaller than 0.6 radian.
    a = (r - r.transpose(0, 2, 1)) * 0.5
    sine = a[:, [2, 0, 1], [1, 2, 0]]
    norm = np.linalg.norm(sine, axis=1)
    cosine = (np.trace(r, axis1=1, axis2=2) - 1) / 2
    turn = np.arctan2(norm, cosine)
    return sine * np.divide(turn, norm, out=np.ones_like(norm), where=norm > 0)[:, None]


@dataclass(frozen=True)
class Design:
    distance: np.ndarray
    rotation: np.ndarray
    limit: np.ndarray

    def offsets(self, weights):
        """Each output uses only one row of inputs. Also return its derivatives."""
        n, k = self.distance.shape
        m = self.rotation.shape[1]
        w = np.asarray(weights, float)
        if w.shape != (k + 3 * m,) or not np.isfinite(w).all():
            raise ValueError("coefficient count")
        scale = np.tanh((self.distance @ w[:k]) / MAX_SCALE_CHANGE)
        step = self.rotation @ w[k:].reshape(3, m).T
        turn = np.tanh(step / self.limit[:, None])
        return (
            scale * MAX_SCALE_CHANGE,
            turn * self.limit[:, None],
            1 - scale**2,
            1 - turn**2,
        )


def design(family, delta, counts):
    """Use only stereo geometry and four accepted-match counts."""
    if family not in WIDTH:
        raise ValueError("unknown model")
    if (
        delta.ndim != 3
        or delta.shape[1:] != (4, 4)
        or not np.isfinite(delta).all()
        or np.any(delta[:, 3] != [0, 0, 0, 1])
        or counts.shape != (len(delta), 4)
        or counts.dtype.kind not in "iu"
        or np.any(counts < 0)
    ):
        raise ValueError("invalid camera inputs")
    tracks, support, landmarks, long = counts.T
    if np.any(support > tracks) or np.any(long > landmarks):
        raise ValueError("inconsistent support")
    r = delta[:, :3, :3]
    t = delta[:, :3, 3]
    distance = np.linalg.norm(t, axis=1)
    omega = log_rotation(r)
    turn = np.linalg.norm(omega, axis=1)
    if (
        np.any(abs(r.transpose(0, 2, 1) @ r - np.eye(3)) > 1e-6)
        or np.any(np.linalg.det(r) < 0.99999)
        or np.any(turn > 0.60001)
        or np.any(distance > 1.50001)
    ):
        raise ValueError("increment outside camera model")
    x = np.column_stack(
        (
            np.ones(len(delta)),
            distance / 0.2 - 1,
            np.log2((support + 1) / 100.0),
            2 * support / np.maximum(1, tracks) - 1,
            2 * long / np.maximum(1, landmarks) - 1,
            turn / 0.04 - 1,
        )
    ).clip(-1, 1)
    k, m = WIDTH[family]
    if family == "twist":
        angular = np.column_stack((0.0002 * t, 0.001 * omega))
    elif family == "joint":
        angular = np.column_stack((0.0002 * distance[:, None] * x, 0.001 * omega))
    else:
        angular = 0.0002 * distance[:, None] * x[:, :m]
    limit = np.maximum(1e-15, 0.0005 * distance + 0.0025 * turn)
    return Design(0.002 * x[:, :k], angular, limit)


@dataclass(frozen=True)
class Correction:
    family: str
    scale: float
    weights: tuple = ()

    def __post_init__(self):
        if (
            self.family not in WIDTH
            or type(self.scale) is not float
            or not 0.95 <= self.scale <= 1.05
            or (self.family == "factory" and self.scale != 1.0)
            or type(self.weights) is not tuple
            or len(self.weights) != width(self.family)
            or any(
                type(x) is not float or not np.isfinite(x) or abs(x) > 100
                for x in self.weights
            )
        ):
            raise ValueError("invalid stereo correction")

    def step(self, increment, *, tracks, supported, landmarks, long):
        """One increment at a time. A missing increment stays missing."""
        if increment is None:
            return None
        values = np.asarray(increment, float)[None]
        signals = design(
            self.family, values, np.asarray([[tracks, supported, landmarks, long]])
        )
        delta, turn, *_ = signals.offsets(self.weights)
        output = values[0].copy()
        if self.family in ANGULAR:
            output[:3, :3] = rotations(turn)[0][0] @ output[:3, :3]
        output[:3, 3] *= self.scale + delta[0]
        return output


def apply(correction, rows):
    """Preserve every original decision and clock, including failed intervals."""
    output = []
    for row in rows:
        if row["accepted"] is not (row["transform"] is not None):
            raise ValueError("contradictory acceptance state")
        result = correction.step(
            row["transform"],
            tracks=row["tracks"],
            supported=row["supported"],
            landmarks=row["landmarks"],
            long=row["long"],
        )
        output.append(dict(row, transform=None if result is None else result.tolist()))
    return output
